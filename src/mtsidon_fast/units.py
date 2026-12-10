"""A residual unit of the waveform decoder as two Triton kernels on tensor cores.

A unit is x + mix(snake(conv(snake(x)))): a dilated convolution of 7 taps, a convolution of 1 tap, two Snake
activations and a sum. As separate operations these are eleven passes over activations of hundreds of megabytes,
and at the decoder's narrow, high-rate layers the passes, not the arithmetic, set the time. Here, with u = snake(x)
already at hand:

    `_conv_snake`   h = snake(conv(u))                 reads u (7 taps), writes h
    `_mix_add`      x' = x + mix(h), u' = snake'(x')   reads h and x, writes x' over x and u' over u

so a unit is three reads and three writes, and u' is the next unit's input. Sums are accumulated in float32 and
rounded to the storage precision once per kernel. Memory is channels last: [B T, C], a row per sample.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor, nn

CONV_CONFIGS = [triton.Config({"BT": bt, "NB": nb}, num_warps=w, num_stages=s)
                for bt, nb, w, s in ((32, 3, 4, 2), (64, 3, 4, 2), (64, 3, 8, 2), (128, 3, 8, 2), (32, 6, 4, 2),
                                     (64, 6, 4, 2), (128, 6, 8, 2), (16, 3, 4, 2))]


@triton.autotune(configs=CONV_CONFIGS, key=["C"])
@triton.jit
def _conv_snake(U, W, BIAS, A, R, H, T, ROWS, D,
                C: tl.constexpr, K: tl.constexpr, BT: tl.constexpr, NB: tl.constexpr):
    """H[n, :] = snake(BIAS + sum_j U[n + (j - K // 2) D, :] @ W[j]) for rows n of sequences of T rows (taps
    outside a sequence are zero). W [K, C, C] (tap, in, out); A, R [C] float32: the Snake's alpha and 1 / alpha."""
    CB: tl.constexpr = C // NB
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    out = tl.program_id(1) * CB + tl.arange(0, CB)
    t = rows % T
    live = rows < ROWS
    acc = tl.zeros((BT, CB), dtype=tl.float32)
    for j in tl.static_range(K):
        shift = (j - K // 2) * D
        ok = live & (t + shift >= 0) & (t + shift < T)
        base = (rows + shift) * C
        for k in tl.static_range(NB):
            cols = k * CB + tl.arange(0, CB)
            a = tl.load(U + base[:, None] + cols[None, :], mask=ok[:, None], other=0.0)
            w = tl.load(W + (j * C + cols[:, None]) * C + out[None, :])
            acc = tl.dot(a, w, acc)
    acc += tl.load(BIAS + out)[None, :]
    s = tl.sin(acc * tl.load(A + out)[None, :])
    acc += tl.load(R + out)[None, :] * s * s
    tl.store(H + rows[:, None] * C + out[None, :], acc.to(H.dtype.element_ty), mask=live[:, None])


@triton.autotune(configs=CONV_CONFIGS, key=["C", "NEXT"])
@triton.jit
def _mix_add(HID, W, BIAS, X, A, R, XO, UO, ROWS,
             C: tl.constexpr, NEXT: tl.constexpr, BT: tl.constexpr, NB: tl.constexpr):
    """XO = X + BIAS + HID @ W (W [C, C]: in, out) and, with NEXT, UO = snake(XO) with alpha A and 1 / alpha R."""
    CB: tl.constexpr = C // NB
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    out = tl.program_id(1) * CB + tl.arange(0, CB)
    live = rows < ROWS
    index = rows[:, None] * C + out[None, :]
    acc = tl.load(X + index, mask=live[:, None], other=0.0).to(tl.float32) + tl.load(BIAS + out)[None, :]
    for k in tl.static_range(NB):
        cols = k * CB + tl.arange(0, CB)
        h = tl.load(HID + rows[:, None] * C + cols[None, :], mask=live[:, None], other=0.0)
        w = tl.load(W + cols[:, None] * C + out[None, :])
        acc = tl.dot(h, w, acc)
    tl.store(XO + index, acc.to(XO.dtype.element_ty), mask=live[:, None])
    if NEXT:
        s = tl.sin(acc * tl.load(A + out)[None, :])
        acc += tl.load(R + out)[None, :] * s * s
        tl.store(UO + index, acc.to(UO.dtype.element_ty), mask=live[:, None])


class Unit(nn.Module):
    """One residual unit, from its two convolutions (Conv2d on [B, C, 1, T], channels last) and its second Snake's
    alpha; `following`: the alpha of the Snake applied to the unit's output next (None: not applied here)."""

    def __init__(self, conv: nn.Conv2d, mix: nn.Conv2d, alpha: Tensor, following: Tensor | None,
                 dtype: torch.dtype = torch.float16):
        super().__init__()
        self.channels = conv.in_channels
        self.dilation = conv.dilation[1]
        self.taps = conv.kernel_size[1]
        if self.channels % 6 or conv.out_channels != self.channels or mix.kernel_size[1] != 1:
            raise ValueError("a unit needs equal channel counts divisible by 6 and a one-tap second convolution")
        f32 = dict(dtype=torch.float32)
        self.register_buffer("w", conv.weight.data[:, :, 0].permute(2, 1, 0).contiguous().to(dtype))  # [K, in, out]
        self.register_buffer("b", conv.bias.data.to(**f32).contiguous())
        self.register_buffer("m", mix.weight.data[:, :, 0, 0].t().contiguous().to(dtype))  # [in, out]
        self.register_buffer("mb", mix.bias.data.to(**f32).contiguous())
        alpha = alpha.flatten().to(**f32)
        self.register_buffer("a", alpha.contiguous())
        self.register_buffer("r", (alpha + 1e-9).reciprocal().contiguous())
        self.next = following is not None
        following = alpha if following is None else following.flatten().to(**f32)
        self.register_buffer("na", following.contiguous())
        self.register_buffer("nr", (following + 1e-9).reciprocal().contiguous())

    def conv(self, u: Tensor, h: Tensor) -> None:
        """u, h [B, C, 1, T] channels last: h = snake(conv(u))."""
        batch, channels, _, length = u.shape
        rows = batch * length
        grid = lambda meta: (triton.cdiv(rows, meta["BT"]), meta["NB"])  # noqa: E731
        _conv_snake[grid](u, self.w, self.b, self.a, self.r, h, length, rows, self.dilation, C=channels,
                          K=self.taps)

    def mix(self, h: Tensor, x: Tensor, x_out: Tensor, u_out: Tensor) -> None:
        """x_out = x + mix(h) and, if the unit has a following Snake, u_out = snake(x_out); x_out may be x."""
        batch, channels, _, length = x.shape
        rows = batch * length
        grid = lambda meta: (triton.cdiv(rows, meta["BT"]), meta["NB"])  # noqa: E731
        _mix_add[grid](h, self.m, self.mb, x, self.na, self.nr, x_out, u_out, rows, C=channels, NEXT=self.next)

    def tune(self, elements: int = 2**25) -> None:
        """Let the kernels choose their configurations now, on scratch tensors: the first call with a channel
        count runs every candidate on its arguments, which an in-place call must not be."""
        shape = (1, self.channels, 1, max(256, elements // self.channels))
        make = lambda: torch.randn(shape, device=self.w.device, dtype=self.w.dtype).contiguous(  # noqa: E731
            memory_format=torch.channels_last)
        u, x = make(), make()
        h, x_out, u_out = torch.empty_like(u), torch.empty_like(u), torch.empty_like(u)
        self.conv(u, h)
        self.mix(h, x, x_out, u_out)

    def forward(self, x: Tensor, u: Tensor, h: Tensor) -> None:
        """x, u = snake(x), and a scratch h, all [B, C, 1, T] channels last: x becomes the unit's output and u
        the following Snake of it (if the unit has one)."""
        if x.numel() >= 2**31:
            raise ValueError("too many elements for one call; decode fewer rows at a time")
        self.conv(u, h)
        self.mix(h, x, x, u)
