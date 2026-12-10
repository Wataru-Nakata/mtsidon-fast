"""The residual units of the waveform decoder with Triton kernels on tensor cores.

A unit is x + mix(snake(conv(snake(x)))): a dilated convolution of 7 taps, a convolution of 1 tap, two Snake
activations and a sum. As separate operations these are eleven passes over activations of hundreds of megabytes,
and at the decoder's narrow, high-rate layers the passes, not the arithmetic, set the time. With u = snake(x)
already at hand, a unit here is

    h = conv(u)                                  cuDNN ("hybrid"), or a kernel that also applies the Snake
    x' = x + mix(snake(h)), u' = snake'(x')      `_mix_add`: reads h and x, writes x' over x and u' over u

and u' is the next operation's input (the next unit's convolution, the next block's upsampling or the last
convolution), so that no Snake is a pass of its own. Sums are accumulated in float32 and rounded to the storage
precision once per kernel. Memory is channels last: [B T, C], a row per sample.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor, nn

MODES = ("hybrid", "kernel", "rows")  # the convolution: cuDNN's, `_conv_snake`, `_conv_rows`
FAST_SIN = True  # the Snakes' sin^2 by `_sin2` rather than the library's sine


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

TILE_CONFIGS = [triton.Config({"BT": bt, "NB": nb}, num_warps=w, num_stages=2)
                for bt, nb, w in ((32, 3, 4), (64, 3, 4), (64, 3, 8), (128, 3, 8), (64, 6, 4), (128, 6, 8))]
ROW_CONFIGS = [triton.Config({"BT": bt, "NB": nb, "TILES": n}, num_warps=w, num_stages=s)
               for bt, nb, n, w, s in ((64, 3, 16, 4, 2), (64, 3, 16, 8, 2), (128, 3, 8, 8, 2), (32, 3, 32, 4, 2),
                                       (64, 6, 16, 4, 2), (128, 6, 16, 8, 2), (64, 3, 16, 4, 3))]


@triton.autotune(configs=TILE_CONFIGS, key=["C"])
@triton.jit
def _conv_snake(U, W, BIAS, A, R, H, T, ROWS, D,
                C: tl.constexpr, K: tl.constexpr, FAST: tl.constexpr, BT: tl.constexpr, NB: tl.constexpr):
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
    acc += tl.load(R + out)[None, :] * _sin2(acc * tl.load(A + out)[None, :], FAST)
    tl.store(H + rows[:, None] * C + out[None, :], acc.to(H.dtype.element_ty), mask=live[:, None])


@triton.jit
def _weights(W, cols, out, C: tl.constexpr):
    """The seven taps' weights [len(cols), len(out)] of W [7, C, C] (tap, in, out)."""
    CC: tl.constexpr = C * C
    base = W + cols[:, None] * C + out[None, :]
    return (tl.load(base), tl.load(base + CC), tl.load(base + 2 * CC), tl.load(base + 3 * CC),
            tl.load(base + 4 * CC), tl.load(base + 5 * CC), tl.load(base + 6 * CC))


@triton.jit
def _tap(acc, U, rows, t, live, T, shift, cols, w, C: tl.constexpr):
    ok = live & (t + shift >= 0) & (t + shift < T)
    a = tl.load(U + (rows + shift)[:, None] * C + cols[None, :], mask=ok[:, None], other=0.0)
    return tl.dot(a, w, acc)


@triton.autotune(configs=ROW_CONFIGS, key=["C"])
@triton.jit
def _conv_rows(U, W, BIAS, A, R, H, T, ROWS, D,
               C: tl.constexpr, FAST: tl.constexpr, BT: tl.constexpr, NB: tl.constexpr, TILES: tl.constexpr):
    """`_conv_snake` for 7 taps, a program keeping its weights while it goes through TILES tiles of BT rows: at
    narrow layers a tile's weights are larger than its activations, and loading them per tile costs more than the
    products. The input channels are taken as two power-of-two groups, 2 C / 3 and C / 3."""
    CB: tl.constexpr = C // NB
    I1: tl.constexpr = C // 3 * 2
    I2: tl.constexpr = C // 3
    out = tl.program_id(1) * CB + tl.arange(0, CB)
    c1 = tl.arange(0, I1)
    c2 = I1 + tl.arange(0, I2)
    p0, p1, p2, p3, p4, p5, p6 = _weights(W, c1, out, C)
    q0, q1, q2, q3, q4, q5, q6 = _weights(W, c2, out, C)
    bias = tl.load(BIAS + out)
    alpha = tl.load(A + out)
    recip = tl.load(R + out)
    first = tl.program_id(0) * (BT * TILES)
    for i in range(TILES):
        rows = first + i * BT + tl.arange(0, BT)
        t = rows % T
        live = rows < ROWS
        acc = tl.zeros((BT, CB), dtype=tl.float32)
        acc = _tap(acc, U, rows, t, live, T, -3 * D, c1, p0, C)
        acc = _tap(acc, U, rows, t, live, T, -3 * D, c2, q0, C)
        acc = _tap(acc, U, rows, t, live, T, -2 * D, c1, p1, C)
        acc = _tap(acc, U, rows, t, live, T, -2 * D, c2, q1, C)
        acc = _tap(acc, U, rows, t, live, T, -D, c1, p2, C)
        acc = _tap(acc, U, rows, t, live, T, -D, c2, q2, C)
        acc = _tap(acc, U, rows, t, live, T, 0, c1, p3, C)
        acc = _tap(acc, U, rows, t, live, T, 0, c2, q3, C)
        acc = _tap(acc, U, rows, t, live, T, D, c1, p4, C)
        acc = _tap(acc, U, rows, t, live, T, D, c2, q4, C)
        acc = _tap(acc, U, rows, t, live, T, 2 * D, c1, p5, C)
        acc = _tap(acc, U, rows, t, live, T, 2 * D, c2, q5, C)
        acc = _tap(acc, U, rows, t, live, T, 3 * D, c1, p6, C)
        acc = _tap(acc, U, rows, t, live, T, 3 * D, c2, q6, C)
        acc += bias[None, :]
        acc += recip[None, :] * _sin2(acc * alpha[None, :], FAST)
        tl.store(H + rows[:, None] * C + out[None, :], acc.to(H.dtype.element_ty), mask=live[:, None])


@triton.autotune(configs=TILE_CONFIGS, key=["C", "SNAKE", "KEEP", "NEXT"])
@triton.jit
def _mix_add(HID, W, BIAS, X, IA, IR, A, R, XO, UO, ROWS,
             C: tl.constexpr, SNAKE: tl.constexpr, KEEP: tl.constexpr, NEXT: tl.constexpr, FAST: tl.constexpr,
             BT: tl.constexpr, NB: tl.constexpr):
    """x' = X + BIAS + h @ W with W [C, C] (in, out) and h = HID, or with SNAKE its Snake (alpha IA, 1 / alpha IR,
    rounded to the storage precision as a stored Snake would be). KEEP: XO = x'. NEXT: UO = snake(x') with alpha A
    and 1 / alpha R."""
    CB: tl.constexpr = C // NB
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    out = tl.program_id(1) * CB + tl.arange(0, CB)
    live = rows < ROWS
    index = rows[:, None] * C + out[None, :]
    acc = tl.load(X + index, mask=live[:, None], other=0.0).to(tl.float32) + tl.load(BIAS + out)[None, :]
    for k in tl.static_range(NB):
        cols = k * CB + tl.arange(0, CB)
        h = tl.load(HID + rows[:, None] * C + cols[None, :], mask=live[:, None], other=0.0)
        if SNAKE:
            f = h.to(tl.float32)
            h = (f + tl.load(IR + cols)[None, :] * _sin2(f * tl.load(IA + cols)[None, :], FAST)).to(
                HID.dtype.element_ty)
        w = tl.load(W + cols[:, None] * C + out[None, :])
        acc = tl.dot(h, w, acc)
    if KEEP:
        tl.store(XO + index, acc.to(XO.dtype.element_ty), mask=live[:, None])
    if NEXT:
        acc += tl.load(R + out)[None, :] * _sin2(acc * tl.load(A + out)[None, :], FAST)
        tl.store(UO + index, acc.to(UO.dtype.element_ty), mask=live[:, None])


def _layout(x: Tensor) -> Tensor:
    return x if x.is_contiguous(memory_format=torch.channels_last) else x.contiguous(memory_format=torch.channels_last)


class Unit(nn.Module):
    """One residual unit, from its two convolutions (Conv2d on [B, C, 1, T], channels last), its second Snake's
    alpha and `following`, the alpha of the Snake applied to the unit's output next. mode: see MODES. keep=False:
    the unit's output is only needed through that next Snake, and is not written."""

    def __init__(self, conv: nn.Conv2d, mix: nn.Conv2d, alpha: Tensor, following: Tensor, mode: str = "hybrid",
                 keep: bool = True, dtype: torch.dtype = torch.float16):
        super().__init__()
        self.channels = conv.in_channels
        self.dilation = conv.dilation[1]
        self.mode, self.keep = mode, keep
        if mode not in MODES:
            raise ValueError(f"mode: {mode!r}")
        if (self.channels % 96 or conv.out_channels != self.channels or conv.kernel_size[1] != 7
                or mix.kernel_size[1] != 1):
            raise ValueError("a unit needs a multiple of 96 channels throughout, 7 taps and then 1")
        f32 = dict(dtype=torch.float32)
        if mode != "hybrid":
            self.register_buffer("w", conv.weight.data[:, :, 0].permute(2, 1, 0).contiguous().to(dtype))  # [K, in, out]
            self.register_buffer("b", conv.bias.data.to(**f32).contiguous())
        self.register_buffer("m", mix.weight.data[:, :, 0, 0].t().contiguous().to(dtype))  # [in, out]
        self.register_buffer("mb", mix.bias.data.to(**f32).contiguous())
        alpha = alpha.flatten().to(**f32)
        following = following.flatten().to(**f32)
        self.register_buffer("a", alpha.contiguous())
        self.register_buffer("r", (alpha + 1e-9).reciprocal().contiguous())
        self.register_buffer("na", following.contiguous())
        self.register_buffer("nr", (following + 1e-9).reciprocal().contiguous())

    def conv(self, u: Tensor, h: Tensor) -> None:
        """u, h [B, C, 1, T] channels last: h = snake(conv(u)), by the kernel of the unit's mode."""
        batch, channels, _, length = u.shape
        rows = batch * length
        if self.mode == "rows":
            grid = lambda meta: (triton.cdiv(rows, meta["BT"] * meta["TILES"]), meta["NB"])  # noqa: E731
            _conv_rows[grid](u, self.w, self.b, self.a, self.r, h, length, rows, self.dilation, C=channels,
                             FAST=FAST_SIN)
        else:
            grid = lambda meta: (triton.cdiv(rows, meta["BT"]), meta["NB"])  # noqa: E731
            _conv_snake[grid](u, self.w, self.b, self.a, self.r, h, length, rows, self.dilation, C=channels, K=7,
                              FAST=FAST_SIN)

    def mix(self, h: Tensor, x: Tensor, x_out: Tensor, u_out: Tensor, snake: bool) -> None:
        """x_out = x + mix(h), or with snake=True x + mix(snake(h)), written if the unit keeps its output, and
        u_out = the following Snake of it. x_out may be x, and u_out anything but h and x."""
        batch, channels, _, length = x.shape
        rows = batch * length
        grid = lambda meta: (triton.cdiv(rows, meta["BT"]), meta["NB"])  # noqa: E731
        _mix_add[grid](h, self.m, self.mb, x, self.a, self.r, self.na, self.nr, x_out, u_out, rows, C=channels,
                       SNAKE=snake, KEEP=self.keep, NEXT=True, FAST=FAST_SIN)

    def tune(self, elements: int = 2**25) -> None:
        """Let the kernels choose their configurations now, on scratch tensors: the first call with a channel
        count runs every candidate on its arguments, which an in-place call must not be."""
        shape = (1, self.channels, 1, max(256, elements // self.channels))
        make = lambda: _layout(torch.randn(shape, device=self.m.device, dtype=self.m.dtype))  # noqa: E731
        u, x = make(), make()
        h, x_out, u_out = torch.empty_like(u), torch.empty_like(u), torch.empty_like(u)
        if self.mode != "hybrid":
            self.conv(u, h)
        self.mix(u, x, x_out, u_out, self.mode == "hybrid")

    def forward(self, x: Tensor, u: Tensor, h: Tensor | None, conv: nn.Module) -> None:
        """x, u = snake(x), and (not for "hybrid") a scratch h, all [B, C, 1, T] channels last: u becomes the
        following Snake of the unit's output, and x that output if the unit keeps it. conv: the unit's first
        convolution as a module, used by "hybrid"."""
        if x.numel() >= 2**31:
            raise ValueError("too many elements for one call; decode fewer rows at a time")
        if self.mode == "hybrid":
            self.mix(_layout(conv(u)), x, x, u, True)
        else:
            self.conv(u, h)
            self.mix(h, x, x, u, False)
