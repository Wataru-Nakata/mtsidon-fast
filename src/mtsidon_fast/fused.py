"""The waveform decoder with PyTorch convolutions and one fused Triton kernel per Snake activation.

A Snake, x + sin(alpha x)^2 / alpha, is five elementwise operations: at the decoder's high sample rates each of
them is a pass over hundreds of megabytes, and together they cost more than twice the convolutions. The kernel
here reads each element once and writes it once, computes in float32 whatever the storage precision, and works
in place where the input is not needed again. The convolutions run in cuDNN on channels-last tensors
[B, C, 1, T], whose memory is [B T, C]: the layout the kernel indexes.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor, nn

from .modules import Decoder
from . import units
from .units import Unit, _sin2

_CONFIGS = [triton.Config({"BLOCK_R": r, "BLOCK_C": c}, num_warps=w)
            for r, c, w in ((16, 32, 2), (32, 32, 4), (64, 32, 4), (128, 32, 8), (32, 64, 4), (64, 64, 8))]


@triton.autotune(configs=_CONFIGS, key=["C"])
@triton.jit
def _snake(X, Y, A, R, ROWS, C: tl.constexpr, FAST: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    offs_r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_ok = offs_c < C
    mask = (offs_r < ROWS)[:, None] & c_ok[None, :]
    index = offs_r[:, None] * C + offs_c[None, :]
    x = tl.load(X + index, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(A + offs_c, mask=c_ok, other=1.0)
    r = tl.load(R + offs_c, mask=c_ok, other=0.0)
    tl.store(Y + index, (x + r[None, :] * _sin2(x * a[None, :], FAST)).to(Y.dtype.element_ty), mask=mask)


_TUNED: set = set()


def _launch(x: Tensor, y: Tensor, alpha: Tensor, recip: Tensor) -> None:
    channels = x.size(1)
    rows = x.numel() // channels
    grid = lambda meta: (triton.cdiv(rows, meta["BLOCK_R"]), triton.cdiv(channels, meta["BLOCK_C"]))  # noqa: E731
    _snake[grid](x, y, alpha, recip, rows, C=channels, FAST=units.FAST_SIN)


def snake(x: Tensor, alpha: Tensor, recip: Tensor, out: Tensor | None = None) -> Tensor:
    """x + recip sin(alpha x)^2 on a channels-last [B, C, 1, T] tensor; alpha, recip: float32 [C]. Written into
    `out` (same shape and layout) when given, else in place. Returns the result."""
    if not x.is_contiguous(memory_format=torch.channels_last):
        x = x.contiguous(memory_format=torch.channels_last)
    if x.numel() >= 2**31:
        raise ValueError("too many elements for one call; decode fewer rows at a time")
    key = (x.size(1), x.dtype, x.device)
    if key not in _TUNED:
        # The kernel picks its block sizes the first time it sees a channel count and precision, by running every
        # candidate on that call's arguments: that call must not be in place, so make it here, on other data.
        _TUNED.add(key)
        scratch = torch.randn(1, key[0], 1, max(1, 2**23 // key[0]), device=x.device,
                              dtype=x.dtype).contiguous(memory_format=torch.channels_last)
        _launch(scratch, torch.empty_like(scratch), alpha, recip)
    _launch(x, x if out is None else out, alpha, recip)
    return x if out is None else out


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

    units: how the residual units of each block are computed, one name for all blocks or one per block. "cudnn":
    convolutions, and a Snake kernel per activation. "kernel" (half precision on a GPU only): everything after a
    unit's dilated convolution in one kernel (mtsidon_fast.units).

    engines: (rows, frames), the most rows and latent frames of a decode, to run the upsampling and the dilated
    convolutions of the blocks `engine_blocks` (all by default) as TensorRT engines (mtsidon_fast.trtconv; half
    precision on a GPU only). They are built here, or read from the directory `cache` when it has them."""

    def __init__(self, decoder: Decoder, dtype: torch.dtype = torch.float16, calibrate: int = 782,
                 units: str | tuple = "cudnn", engines: tuple[int, int] | None = None,
                 engine_blocks: tuple[int, ...] | None = None, cache=None):
        super().__init__()
        self.dtype = dtype
        layers = list(decoder.model)
        blocks = layers[1:-3]
        device = layers[0].weight.device
        modes = [units] * len(blocks) if isinstance(units, str) else list(units)
        if len(modes) != len(blocks) or any(mode not in ("cudnn", "kernel") for mode in modes):
            raise ValueError(f"units: {units!r}")
        if dtype != torch.float16 or device.type != "cuda":
            modes = ["cudnn"] * len(blocks)
        self.modes = modes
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
        self.kernels = nn.ModuleList()  # per block: its units as mtsidon_fast.units.Unit (none for "cudnn")
        self._tables: list[Tensor] = []
        self.plan = []  # per block: (table of its Snake, [(table, table) per residual unit])
        length = calibrate
        for index, block in enumerate(blocks):
            first, up, *residual = block.block
            self.ups.append(_conv2d(up, dtype))
            length *= up.stride[0]
            tables = []
            fused = nn.ModuleList()
            after = blocks[index + 1].block[0] if index + 1 < len(blocks) else layers[-3]  # the Snake after the block
            for i, unit in enumerate(residual):
                a, conv, b, mix = unit.block
                if modes[index] != "cudnn":
                    following = residual[i + 1].block[0] if i + 1 < len(residual) else after
                    fused.append(Unit(_conv2d(mix, dtype), b.alpha.data, following.alpha.data,
                                      keep=i + 1 < len(residual), dtype=dtype))
                conv = _conv2d(conv, dtype)
                if conv.dilation[1] > 1:
                    conv = faster(f"convolution {len(self.convs)} ({conv.in_channels} channels, dilation "
                                  f"{conv.dilation[1]})", conv, Phased, length)
                self.convs.append(conv)
                self.mixes.append(_conv2d(mix, dtype))
                tables.append((self._table(a), self._table(b)))
            self.kernels.append(fused)
            self.plan.append((self._table(first), tables))
        self.final = self._table(layers[-3])
        self.last = faster("last convolution", _conv2d(layers[-2], dtype), _Last, length)
        self._tune()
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
                    unit += 1

    def _table(self, module: nn.Module) -> int:
        alpha = module.alpha.data.flatten().float().contiguous()
        self._tables += [alpha, (alpha + 1e-9).reciprocal().contiguous()]
        return len(self._tables) - 2

    def _apply(self, fn, *args, **kwargs):
        self._tables = [fn(t) for t in self._tables]
        return super()._apply(fn, *args, **kwargs)

    def _snake(self, x: Tensor, table: int, out: Tensor | None = None) -> Tensor:
        return snake(x, self._tables[table], self._tables[table + 1], out)

    def _tune(self) -> None:
        """Let the kernel choose its block sizes now (see `snake`) rather than in the first decode."""
        for i in range(0, len(self._tables), 2):
            alpha = self._tables[i]
            if alpha.is_cuda:
                x = torch.zeros(1, alpha.numel(), 1, 1, device=alpha.device,
                                dtype=self.dtype).contiguous(memory_format=torch.channels_last)
                snake(x, alpha, self._tables[i + 1])

    def _block(self, index: int, x: Tensor) -> Tensor:
        """The residual units of block `index` on its upsampled input x [B, C, 1, T], and the Snake that follows
        the block (the next block's, or the one before the last convolution). x may be overwritten."""
        tables = self.plan[index][1]
        following = self.plan[index + 1][0] if index + 1 < len(self.plan) else self.final
        unit = sum(len(units) for _, units in self.plan[:index])
        if self.modes[index] == "cudnn":
            for first, second in tables:
                y = self.convs[unit](self._snake(x, first, torch.empty_like(x)))  # x is needed for the sum
                y = self.mixes[unit](self._snake(y, second))
                x = y.add_(x)
                unit += 1
            return self._snake(x, following)
        u = self._snake(x, tables[0][0], torch.empty_like(x))
        for kernel in self.kernels[index]:
            kernel(self.convs[unit](u), x, u)
            unit += 1
        return u

    @torch.no_grad()
    def forward(self, z: Tensor) -> Tensor:
        if self._stream is None:
            return self._decode(z)
        current = torch.cuda.current_stream(z.device)
        self._stream.wait_stream(current)
        with torch.cuda.stream(self._stream):
            out = self._decode(z)
        current.wait_stream(self._stream)
        return out

    def _decode(self, z: Tensor) -> Tensor:
        x = z.to(self.dtype).unsqueeze(2).contiguous(memory_format=torch.channels_last)
        u = self._snake(self.first(x), self.plan[0][0])
        for index, up in enumerate(self.ups):
            u = self._block(index, up(u).contiguous(memory_format=torch.channels_last))
        return torch.tanh(self.last(u)).squeeze(2)
