"""The waveform decoder with library convolutions and fused Triton kernels for everything between them.

A Snake, x + sin(alpha x)^2 / alpha, is five elementwise operations: at the decoder's high sample rates each of
them is a pass over hundreds of megabytes, and together they cost more than twice the convolutions. The kernels
here read each element once and write it once, compute in float32 whatever the storage precision, and work in
place where the input is not needed again: one for a Snake, one for the sum that ends a residual unit together
with the Snake that follows it. They index the memory flat (a channels-last [B, C, 1, T] tensor is [B T, C], so
an element's channel is its offset modulo C), which moves 3.5 TB/s on an H200 where a copy moves 4.0 and a kernel
over [rows, 32 channels] tiles moved 2.0.

The convolutions run in cuDNN, or as one-layer TensorRT engines (mtsidon_fast.trtconv).

What was tried and is not here, for 4 x 367,680 samples of 96 channels: the dilated convolution as a Triton
kernel (1.27 ms; cuDNN 0.84, TensorRT 0.42), and one kernel for everything after it (Snake, 1-tap convolution on
tensor cores, sum, Snake: 0.62 ms, and 1.16 ms at 768 channels, against 0.62 and 0.17 ms for the passes here).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor, nn

from .modules import Decoder

FAST_SIN = True  # in half precision, the Snakes' sin^2 by a polynomial (`_sin2`) rather than the library's sine
BLOCK, WARPS = 2048, 4  # elements per program and warps of the two kernels (tools/probe_pointwise.py)


@triton.jit
def _sin2(y, FAST: tl.constexpr):
    """sin(y)^2 for float32 y. FAST: y is reduced to r within pi / 4 of a multiple k of pi / 2 (pi / 2 in three
    parts, the first with few bits, so that k times it is exact), sin(r)^2 is a polynomial in r^2 with an error
    below 1e-8, and an odd k gives 1 minus it; as exact as the library's sine for the |y| below about 1e5 that
    activations take (1.2e-7 against 1.3e-7 in float32)."""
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
def _snake(X, Y, A, R, L, N, T, C: tl.constexpr, MASK: tl.constexpr, FAST: tl.constexpr, BLOCK: tl.constexpr):
    """Y = snake(X). With MASK, a row's samples from its length L[row] on are written as zeros."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offs < N
    channel = offs % C
    x = tl.load(X + offs, mask=live, other=0.0).to(tl.float32)
    y = x + tl.load(R + channel) * _sin2(x * tl.load(A + channel), FAST)
    if MASK:
        y = tl.where((offs // C) % T < tl.load(L + offs // (C * T), mask=live, other=0), y, 0.0)
    tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=live)


@triton.jit
def _add_snake(H, X, XO, UO, A, R, L, N, T, C: tl.constexpr, MASK: tl.constexpr, KEEP: tl.constexpr,
               FAST: tl.constexpr, BLOCK: tl.constexpr):
    """s = X + H, written to XO if KEEP, and UO = snake(s) (of the float32 sum). With MASK, a row's samples from
    its length L[row] on are zeros in both."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offs < N
    channel = offs % C
    x = tl.load(X + offs, mask=live, other=0.0).to(tl.float32) + tl.load(H + offs, mask=live, other=0.0).to(tl.float32)
    if MASK:
        x = tl.where((offs // C) % T < tl.load(L + offs // (C * T), mask=live, other=0), x, 0.0)
    if KEEP:
        tl.store(XO + offs, x.to(XO.dtype.element_ty), mask=live)
    y = x + tl.load(R + channel) * _sin2(x * tl.load(A + channel), FAST)
    tl.store(UO + offs, y.to(UO.dtype.element_ty), mask=live)


def _fast(x: Tensor) -> bool:
    return FAST_SIN and x.dtype != torch.float32  # float32 is the exact configuration: the library's sine


def _layout(x: Tensor) -> Tensor:
    if x.numel() >= 2**31:
        raise ValueError("too many elements for one call; decode fewer rows at a time")
    return x if x.is_contiguous(memory_format=torch.channels_last) else x.contiguous(memory_format=torch.channels_last)


def snake(x: Tensor, alpha: Tensor, recip: Tensor, out: Tensor | None = None,
          lengths: Tensor | None = None) -> Tensor:
    """x + recip sin(alpha x)^2 on a channels-last [B, C, 1, T] tensor; alpha, recip: float32 [C]. Written into
    `out` (same shape and layout) when given, else in place. Returns the result. lengths: int32 [B], the valid
    samples of each row; the result is zero from there on (snake(0) is 0, so this is the Snake of a row whose
    padding is zero)."""
    x = _layout(x)
    out = x if out is None else out
    n = x.numel()
    _snake[(triton.cdiv(n, BLOCK),)](x, out, alpha, recip, alpha if lengths is None else lengths, n, x.size(3),
                                     C=x.size(1), MASK=lengths is not None, FAST=_fast(x), BLOCK=BLOCK,
                                     num_warps=WARPS)
    return out


def add_snake(h: Tensor, x: Tensor, u: Tensor, alpha: Tensor, recip: Tensor, keep: bool = True,
              lengths: Tensor | None = None) -> None:
    """x += h (not written with keep=False) and u = snake(x + h), on channels-last [B, C, 1, T] tensors of one
    shape; u may be any of them. lengths: int32 [B], the valid samples of each row; the sum and u are zero from
    there on."""
    h = _layout(h)
    n = x.numel()
    _add_snake[(triton.cdiv(n, BLOCK),)](h, x, x, u, alpha, recip, alpha if lengths is None else lengths, n,
                                         x.size(3), C=x.size(1), MASK=lengths is not None, KEEP=keep,
                                         FAST=_fast(x), BLOCK=BLOCK, num_warps=WARPS)


def _conv2d(conv: nn.Module, dtype: torch.dtype) -> nn.Module:
    """A Conv1d or ConvTranspose1d -> the same convolution on [B, C, 1, T], channels last, in `dtype`."""
    kind = nn.ConvTranspose2d if isinstance(conv, nn.ConvTranspose1d) else nn.Conv2d
    out = kind(conv.in_channels, conv.out_channels, (1, conv.kernel_size[0]), stride=(1, conv.stride[0]),
               padding=(0, conv.padding[0]), dilation=(1, conv.dilation[0]))
    out.weight.data = conv.weight.data.unsqueeze(2).clone()
    out.bias.data = conv.bias.data.clone()
    return out.to(conv.weight.device, dtype).to(memory_format=torch.channels_last).requires_grad_(False)


class Phased(nn.Module):
    """A convolution along time with dilation d, computed as an undilated one over [B, C, T / d, d].

    In channels-last memory [B, T, C] is also [B, T / d, d, C]: sample t = d m + p is row m, column p, and a tap
    d samples away is the next row of the same column. So the dilated convolution is a (k, 1) convolution on a
    view, with no copy when d divides T (otherwise T is padded with zeros, which is the convolution's own
    padding, and cut back). cuDNN's half-precision dilated convolutions are, for some shapes, hundreds of times
    slower than its undilated ones."""

    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        self.dilation = conv.dilation[1]
        self.conv = nn.Conv2d(conv.in_channels, conv.out_channels, (conv.kernel_size[1], 1),
                              padding=(conv.padding[1] // self.dilation, 0))
        self.conv.weight.data = conv.weight.data.transpose(2, 3).clone()
        self.conv.bias.data = conv.bias.data.clone()
        self.conv = self.conv.to(conv.weight.device, conv.weight.dtype).to(memory_format=torch.channels_last)
        self.conv.requires_grad_(False)

    def forward(self, x: Tensor) -> Tensor:
        rows, channels, _, length = x.shape
        d = self.dilation
        pad = -length % d
        if pad:
            x = torch.nn.functional.pad(x, (0, pad))
        x = x.contiguous(memory_format=torch.channels_last)
        y = self.conv(x.permute(0, 2, 3, 1).reshape(rows, (length + pad) // d, d, channels).permute(0, 3, 1, 2))
        y = y.permute(0, 2, 3, 1).reshape(rows, 1, length + pad, -1).permute(0, 3, 1, 2)
        return y[..., :length].contiguous(memory_format=torch.channels_last) if pad else y


def _dilated(phased: Phased) -> nn.Conv2d:
    """The dilated convolution a Phased was made from."""
    inner = phased.conv
    conv = nn.Conv2d(inner.in_channels, inner.out_channels, (1, inner.kernel_size[0]), dilation=(1, phased.dilation),
                     padding=(0, inner.padding[0] * phased.dilation))
    conv.weight.data = inner.weight.data.transpose(2, 3).clone()
    conv.bias.data = inner.bias.data.clone()
    return conv.to(inner.weight.device, inner.weight.dtype).requires_grad_(False)


class _Last(nn.Module):
    """The last convolution (one output channel) with its output padded to eight channels: cuDNN's fast
    half-precision path needs it."""

    def __init__(self, conv: nn.Conv2d, width: int = 8):
        super().__init__()
        self.conv = nn.Conv2d(conv.in_channels, width, conv.kernel_size, padding=conv.padding)
        self.conv.weight.data.zero_()
        self.conv.bias.data.zero_()
        self.conv.weight.data[:conv.out_channels] = conv.weight.data
        self.conv.bias.data[:conv.out_channels] = conv.bias.data
        self.conv = self.conv.to(conv.weight.device, conv.weight.dtype).to(memory_format=torch.channels_last)
        self.conv.requires_grad_(False)
        self.outputs = conv.out_channels

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)[:, :self.outputs]


MARGIN = 1.5


def _seconds(module, x: Tensor, runs: int = 3) -> float:
    import time

    module(x)
    best = float("inf")
    for _ in range(runs):
        torch.cuda.synchronize(x.device)
        start = time.perf_counter()
        module(x)
        torch.cuda.synchronize(x.device)
        best = min(best, time.perf_counter() - start)
    return best


class FusedDecoder(nn.Module):
    """decoder(z [B, D, T]) -> [B, 1, samples_of(T)] in `dtype`: mtsidon_fast.modules.Decoder's function.

    In half precision each dilated convolution is run as cuDNN's own or as `Phased`, and the last convolution
    with one output channel or eight: both forms are timed once here, on an input of `calibrate` frames, and the
    alternative is taken where it is at least MARGIN times faster, so that near-ties do not change the computation
    from one load to the next (`choices` records the outcome). calibrate=0 keeps cuDNN's own convolutions.

    engines: (rows, frames), the most rows and latent frames of a decode, to run the convolutions of the blocks
    `engine_blocks` (all by default) as TensorRT engines (mtsidon_fast.trtconv; half precision on a GPU only).
    They are built here, or read from the directory `cache` when it has them. TensorRT's half-precision
    convolutions are faster than cuDNN's but accumulate in half precision: the wider the layer, the more it costs
    in accuracy (mtsidon_fast.decoder.WaveDecoder has the numbers).

    forward(z, lengths): rows of different lengths in one decode. z is zero from each row's length (latent
    frames) on, and every Snake and sum writes zeros beyond the row's samples at its rate, so each convolution
    sees what it sees at the end of a sequence: zeros. A row's samples are then those of the row decoded alone
    (`samples_of(length)` of them; what follows them in the output is not meaningful)."""

    def __init__(self, decoder: Decoder, dtype: torch.dtype = torch.float16, calibrate: int = 782,
                 engines: tuple[int, int] | None = None, engine_blocks: tuple[int, ...] | None = None, cache=None):
        super().__init__()
        self.dtype = dtype
        layers = list(decoder.model)
        blocks = layers[1:-3]
        device = layers[0].weight.device
        choose = dtype != torch.float32 and calibrate > 0 and device.type == "cuda"
        self.choices: dict[str, str] = {}

        def faster(name: str, plain: nn.Module, other, length: int) -> nn.Module:
            if not choose:
                return plain
            other = other(plain)
            x = torch.randn(1, plain.in_channels, 1, length, device=device,
                            dtype=dtype).contiguous(memory_format=torch.channels_last)
            with torch.no_grad():
                times = _seconds(plain, x), _seconds(other, x)
            take = times[1] * MARGIN < times[0]
            self.choices[name] = f"{type(other).__name__ if take else 'cudnn'} " \
                                 f"({times[0] * 1e3:.2f} ms cudnn, {times[1] * 1e3:.2f} ms {type(other).__name__})"
            return other if take else plain

        self.first = _conv2d(layers[0], dtype)
        self.ups, self.convs, self.mixes = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        self.up_lengths: list[tuple[int, int]] = []  # per block (stride, extra): n samples in, n * stride + extra out
        self._tables: list[Tensor] = []
        self.plan = []  # per block: (table of its Snake, [(table, table) per residual unit])
        length = calibrate
        for index, block in enumerate(blocks):
            first, up, *residual = block.block
            self.ups.append(_conv2d(up, dtype))
            self.up_lengths.append((up.stride[0], up.kernel_size[0] - 2 * up.padding[0] - up.stride[0]))
            length *= up.stride[0]
            tables = []
            for unit in residual:
                a, conv, b, mix = unit.block
                conv = _conv2d(conv, dtype)
                if conv.dilation[1] > 1:
                    conv = faster(f"convolution {len(self.convs)} ({conv.in_channels} channels, dilation "
                                  f"{conv.dilation[1]})", conv, Phased, length)
                self.convs.append(conv)
                self.mixes.append(_conv2d(mix, dtype))
                tables.append((self._table(a), self._table(b)))
            self.plan.append((self._table(first), tables))
        self.final = self._table(layers[-3])
        self.last = faster("last convolution", _conv2d(layers[-2], dtype), _Last, length)
        self._stream = None
        if engines is not None and dtype == torch.float16 and device.type == "cuda":
            from .trtconv import TrtConv

            self._stream = torch.cuda.Stream(device)  # TensorRT synchronizes the default stream at every call

            most_rows, most_frames = engines
            rows = (1, min(4, most_rows), most_rows)
            rate, unit = 1, 0
            for index, up in enumerate(self.ups):
                use = engine_blocks is None or index in engine_blocks
                frames = tuple(n * rate for n in (1, min(calibrate or most_frames, most_frames), most_frames))
                if use:
                    self.ups[index] = TrtConv(up, rows, frames, cache=cache, name=f"up{index}")
                rate *= up.stride[1]
                # an upsampled length is a few samples short of frames * rate: the bounds are wide enough
                frames = tuple(n * rate for n in (1, min(calibrate or most_frames, most_frames), most_frames))
                for _ in self.plan[index][1]:
                    conv = self.convs[unit]
                    if use:
                        source = conv if isinstance(conv, nn.Conv2d) else _dilated(conv)
                        self.convs[unit] = TrtConv(source, rows, (1, frames[1], frames[2]), fallback=conv,
                                                   cache=cache, name=f"conv{unit}")
                        self.mixes[unit] = TrtConv(self.mixes[unit], rows, (1, frames[1], frames[2]), cache=cache,
                                                   name=f"mix{unit}")
                    unit += 1

    def _table(self, module: nn.Module) -> int:
        alpha = module.alpha.data.flatten().float().contiguous()
        self._tables += [alpha, (alpha + 1e-9).reciprocal().contiguous()]
        return len(self._tables) - 2

    def _apply(self, fn, *args, **kwargs):
        self._tables = [fn(t) for t in self._tables]
        return super()._apply(fn, *args, **kwargs)

    def _snake(self, x: Tensor, table: int, out: Tensor | None = None, lengths: Tensor | None = None) -> Tensor:
        return snake(x, self._tables[table], self._tables[table + 1], out, lengths)

    def _block(self, index: int, x: Tensor, lengths: Tensor | None = None) -> Tensor:
        """The residual units of block `index` on its upsampled input x [B, C, 1, T], and the Snake that follows
        the block (the next block's, or the one before the last convolution). x is overwritten. lengths: the
        valid samples of each row of x."""
        tables = self.plan[index][1]
        following = self.plan[index + 1][0] if index + 1 < len(self.plan) else self.final
        unit = sum(len(units) for _, units in self.plan[:index])
        u = self._snake(x, tables[0][0], torch.empty_like(x), lengths)  # x is needed for the sum
        for i, (_, second) in enumerate(tables):
            y = self.mixes[unit](self._snake(self.convs[unit](u), second, None, lengths))
            last = i + 1 == len(tables)
            table = following if last else tables[i + 1][0]
            add_snake(y, x, u, self._tables[table], self._tables[table + 1], keep=not last, lengths=lengths)
            unit += 1
        return u

    @torch.no_grad()
    def forward(self, z: Tensor, lengths: Tensor | None = None) -> Tensor:
        if self._stream is None:
            return self._decode(z, lengths)
        current = torch.cuda.current_stream(z.device)
        self._stream.wait_stream(current)
        with torch.cuda.stream(self._stream):
            out = self._decode(z, lengths)
        current.wait_stream(self._stream)
        return out

    def samples_of(self, frames):
        """The samples decoded from `frames` latent frames (an int or a tensor of them)."""
        for stride, extra in self.up_lengths:
            frames = frames * stride + extra
        return frames

    def _decode(self, z: Tensor, lengths: Tensor | None = None) -> Tensor:
        x = z.to(self.dtype).unsqueeze(2).contiguous(memory_format=torch.channels_last)
        valid = None if lengths is None else lengths.to(x.device, torch.int32).contiguous()
        u = self._snake(self.first(x), self.plan[0][0], None, valid)
        for index, up in enumerate(self.ups):
            if valid is not None:
                stride, extra = self.up_lengths[index]
                valid = valid * stride + extra
            u = self._block(index, up(u).contiguous(memory_format=torch.channels_last), valid)
        return torch.tanh(self.last(u)).squeeze(2)
