"""The residual units of the waveform decoder: everything after the dilated convolution in one Triton kernel.

A unit is x + mix(snake(conv(snake(x)))): a dilated convolution of 7 taps, a convolution of 1 tap, two Snake
activations and a sum. As separate operations the part after the dilated convolution is four passes over
activations of hundreds of megabytes, and at the decoder's narrow, high-rate layers the passes, not the
arithmetic, set the time. With u = snake(x) already at hand, a unit here is

    h = conv(u)                                  a convolution library's (cuDNN or TensorRT)
    x' = x + mix(snake(h)), u' = snake'(x')      `_mix`: reads h and x, writes x' over x and u' over u

and u' is the next operation's input (the next unit's convolution, the next block's upsampling or the last
convolution), so that no Snake is a pass of its own. The 1-tap convolution is a matrix product on tensor cores;
sums are accumulated in float32 and rounded to the storage precision once. Memory is channels last: [B T, C], a
row per sample.

The dilated convolution itself was also tried as a kernel (with the first Snake, and with rows looped inside a
program to load the taps' weights once): at 96 channels 1.27 ms against cuDNN's 0.84 ms and TensorRT's 0.42 ms
for 4 x 367,680 samples, so it stays with the libraries.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor, nn

FAST_SIN = True  # the Snakes' sin^2 by `_sin2` rather than the library's sine
CONFIGS = {768: (32, 4), 384: (64, 4), 192: (64, 8), 96: (128, 8)}  # channels: (rows per program, warps)


@triton.jit
def _sin2(y, FAST: tl.constexpr):
    """sin(y)^2 for float32 y. FAST: y is reduced to r within pi / 4 of a multiple k of pi / 2 (pi / 2 in three
    parts, the first with few bits, so that k times it is exact), sin(r)^2 is a polynomial in r^2 with an error
    below 1e-8, and an odd k gives 1 minus it. Several times cheaper than the library's sine, and as exact for the
    |y| below about 1e5 that activations take."""
    if FAST:
        k = tl.floor(y * 0.6366197723675814 + 0.5)
        r = ((y - k * 1.5703125) - k * 4.837512969970703e-4) - k * 7.549789948768648e-8
        t = r * r
        p = t * (1.0 + t * (-0.3333333333333333 + t * (0.044444444444444446 + t * (
            -0.0031746031746031746 + t * (1.4109347442680775e-4 + t * -4.2755579796e-6)))))
        out = tl.where((k.to(tl.int32) & 1) != 0, 1.0 - p, p)
    else:
        s = tl.sin(y)
        out = s * s
    return out


@triton.jit
def _activated(HID, IA, IR, base, cols, live, FAST: tl.constexpr):
    """snake(HID[rows, cols]) in HID's precision."""
    f = tl.load(HID + base + cols[None, :], mask=live[:, None], other=0.0).to(tl.float32)
    return (f + tl.load(IR + cols)[None, :] * _sin2(f * tl.load(IA + cols)[None, :], FAST)).to(HID.dtype.element_ty)


@triton.jit
def _mix(HID, W, BIAS, X, IA, IR, A, R, XO, UO, ROWS,
         C: tl.constexpr, KEEP: tl.constexpr, FAST: tl.constexpr, BT: tl.constexpr):
    """For BT rows n: y = X[n] + BIAS + snake(HID[n]) @ W, written to XO[n] if KEEP, and its Snake to UO[n].
    W [C, C] (in, out); IA, IR and A, R [C] float32: the alpha and 1 / alpha of the Snake on HID and of the one
    on the result. The channels go in three groups (a third of 96 2^k is a power of two, as the matrix products'
    operands must be): the activated HID is made once and used for the three groups of outputs."""
    CB: tl.constexpr = C // 3
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    live = rows < ROWS
    base = rows[:, None] * C
    c0 = tl.arange(0, CB)
    c1 = CB + c0
    c2 = 2 * CB + c0
    h0 = _activated(HID, IA, IR, base, c0, live, FAST)
    h1 = _activated(HID, IA, IR, base, c1, live, FAST)
    h2 = _activated(HID, IA, IR, base, c2, live, FAST)
    for j in tl.static_range(3):
        out = j * CB + c0
        index = base + out[None, :]
        acc = tl.load(X + index, mask=live[:, None], other=0.0).to(tl.float32) + tl.load(BIAS + out)[None, :]
        acc = tl.dot(h0, tl.load(W + c0[:, None] * C + out[None, :]), acc)
        acc = tl.dot(h1, tl.load(W + c1[:, None] * C + out[None, :]), acc)
        acc = tl.dot(h2, tl.load(W + c2[:, None] * C + out[None, :]), acc)
        if KEEP:
            tl.store(XO + index, acc.to(XO.dtype.element_ty), mask=live[:, None])
        acc += tl.load(R + out)[None, :] * _sin2(acc * tl.load(A + out)[None, :], FAST)
        tl.store(UO + index, acc.to(UO.dtype.element_ty), mask=live[:, None])


def _layout(x: Tensor) -> Tensor:
    return x if x.is_contiguous(memory_format=torch.channels_last) else x.contiguous(memory_format=torch.channels_last)


class Unit(nn.Module):
    """The part of a residual unit after its dilated convolution, from the unit's 1-tap convolution (a Conv2d on
    [B, C, 1, T]), the alpha of its second Snake and `following`, the alpha of the Snake applied to the unit's
    output next. keep=False: the unit's output is only needed through that next Snake, and is not written."""

    def __init__(self, mix: nn.Conv2d, alpha: Tensor, following: Tensor, keep: bool = True,
                 dtype: torch.dtype = torch.float16):
        super().__init__()
        self.channels, self.keep = mix.in_channels, keep
        if self.channels % 96 or mix.out_channels != self.channels or mix.kernel_size[1] != 1:
            raise ValueError("a unit needs a multiple of 96 channels throughout and a 1-tap convolution")
        self.register_buffer("m", mix.weight.data[:, :, 0, 0].t().contiguous().to(dtype))  # [in, out]
        self.register_buffer("mb", mix.bias.data.to(torch.float32).contiguous())
        alpha = alpha.flatten().to(torch.float32)
        following = following.flatten().to(torch.float32)
        self.register_buffer("a", alpha.contiguous())
        self.register_buffer("r", (alpha + 1e-9).reciprocal().contiguous())
        self.register_buffer("na", following.contiguous())
        self.register_buffer("nr", (following + 1e-9).reciprocal().contiguous())

    def forward(self, h: Tensor, x: Tensor, u: Tensor, config: tuple[int, int] | None = None) -> None:
        """h: the unit's dilated convolution of its activated input; x: the unit's input; all [B, C, 1, T],
        channels last. x becomes the unit's output (if the unit keeps it) and u the following Snake of it. u may
        be the tensor the convolution read. config: (rows per program, warps), else CONFIGS'."""
        batch, channels, _, length = x.shape
        if x.numel() >= 2**31:
            raise ValueError("too many elements for one call; decode fewer rows at a time")
        rows = batch * length
        rows_per_program, warps = config or CONFIGS.get(channels, (64, 4))
        _mix[(triton.cdiv(rows, rows_per_program),)](
            _layout(h), self.m, self.mb, x, self.a, self.r, self.na, self.nr, x, u, rows, C=channels,
            KEEP=self.keep, FAST=FAST_SIN, BT=rows_per_program, num_warps=warps)
