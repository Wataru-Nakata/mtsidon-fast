"""The waveform decoder: raw latents [K, T, D] -> waveforms [K, 480 T] at 24 kHz.

The decoder is convolutional, with a receptive field of about 11 latent frames on each side, so a long latent is
decoded in pieces of `chunk` frames with `context` frames on both sides where there are any, and the pieces are
joined: every sample is the one a single decode of the whole latent gives (to rounding), whatever the length.
Pieces of equal length are decoded together, `max_rows` at a time.

`many` decodes latents of different lengths. With the fused backend, pieces of similar length are decoded
together, the shorter ones padded: the decoder then keeps zeros beyond each row's end at every layer
(mtsidon_fast.fused), which is what a convolution sees at the end of a sequence, so a row's samples are those of
the row decoded alone.

backend "fused" (the default): PyTorch convolutions in half precision with one fused Triton kernel per Snake
activation (mtsidon_fast.fused). backend "trt": a TensorRT engine (float16 by default) with dynamic batch and
length, built on first use and cached under checkpoint.cache_dir(). backend "torch": the PyTorch modules, in
`dtype` (float32 by default).
"""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from .audio import HOP
from .flops import decoder_per_frame
from .modules import Decoder

EXPORT_VERSION = 3  # bump whenever the exported graph changes
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


@dataclass(frozen=True)
class BuildOptions:
    dtype: str = "float16"
    max_rows: int = 8
    max_frames: int = 782  # the longest piece: chunk + 2 * context
    opt_rows: int = 4
    opt_level: int = 3


class _Graph(nn.Module):
    def __init__(self, decoder: Decoder, dtype: torch.dtype):
        super().__init__()
        self.decoder, self.dtype = decoder, dtype

    def forward(self, z: Tensor) -> Tensor:
        return self.decoder(z.to(self.dtype)).float()


def export_onnx(decoder: Decoder, path: Path, options: BuildOptions) -> None:
    import copy

    dtype = DTYPES[options.dtype]
    graph = _Graph(copy.deepcopy(decoder).to(dtype), dtype).eval()
    device = next(decoder.parameters()).device
    latent = decoder.model[0].in_channels
    rows = torch.export.Dim("rows", min=1, max=max(2, options.max_rows))
    frames = torch.export.Dim("frames", min=1, max=options.max_frames)
    z = torch.randn(2, latent, min(96, options.max_frames - 1), device=device)
    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        torch.onnx.export(graph, (z,), path, input_names=["z"], output_names=["wave"],
                          dynamic_shapes={"z": {0: rows, 2: frames}}, dynamo=True, verbose=False,
                          external_data=True)


class WaveDecoder:
    def __init__(self, decoder: Decoder, *, backend: str = "fused", dtype: str | None = None,
                 chunk: int | None = None, context: int = 16, max_rows: int = 8, budget: int = 3200,
                 slack: int = 350,
                 cache: Path | None = None, tag: str = "decoder", rebuild: bool = False,
                 engines: bool = True, engine_blocks: tuple[int, ...] | None = None):
        """backend "fused" (mtsidon_fast.fused; float16 by default), "trt" (one TensorRT engine of the whole
        decoder) or "torch". Long latents are decoded in pieces of `chunk` frames (3,000 for "fused", else 750)
        with `context` frames around each, at most `budget` frames and `max_rows` rows at a time.

        engines ("fused" in float16): the convolutions of the blocks `engine_blocks` as one-layer TensorRT
        engines, built on first use and kept under `cache`. They are faster than cuDNN's (120 s, 4 speakers: the
        decoder in 113 instead of 151 ms) but accumulate in half precision, which costs the more the wider the
        layer. Against the float32 decoder a waveform is at 45 dB with cuDNN, 44 dB with engines in blocks 2-3,
        38 dB in blocks 1-3 and 31 dB in all four. By default the first block (the widest: 20 dB for 2 % of the
        decoder's time) keeps cuDNN and the others use engines: on 200 utterances and 200 two-speaker mixtures
        the transcripts were the same as with cuDNN, and the waveforms 53 dB from them (33 dB with all four,
        where one transcript of 400 changed)."""
        if chunk is None:
            chunk = 3000 if backend == "fused" else 750
        if engine_blocks is None:
            engine_blocks = tuple(range(1, len(decoder.model) - 4))
        if context < decoder.receptive:
            raise ValueError(f"context must be at least the decoder's receptive field ({decoder.receptive} frames)")
        self.decoder = decoder.eval().requires_grad_(False)
        self.device = next(decoder.parameters()).device
        self.backend, self.chunk, self.context, self.max_rows = backend, chunk, context, max_rows
        # The most frames decoded at once, over all rows: the time per frame does not improve beyond about 3,000
        # (1 x 3,064: 4.26 us, 2 x 3,064: 4.28, 4 x 782: 4.43, 8 x 766: 4.35), and the memory grows with it.
        self.budget = max(budget, chunk + 2 * context)
        self.slack = slack  # many(): what a decode costs whatever it holds, in frames
        self.latent = decoder.model[0].in_channels
        self.per_frame = decoder_per_frame(decoder)  # multiply-adds per latent frame (flops.py)
        self.flops = 0  # of the calls so far
        if backend == "trt":
            from . import trt

            dtype = dtype or "float16"
            self.options = BuildOptions(dtype=dtype, max_rows=max_rows, max_frames=chunk + 2 * context,
                                        opt_rows=min(4, max_rows))
            directory = Path(cache) / tag / trt.engine_tag(EXPORT_VERSION, self.options)
            o = self.options
            profiles = [{"z": ((1, self.latent, 1), (o.opt_rows, self.latent, o.max_frames),
                               (o.max_rows, self.latent, o.max_frames))}]
            path = trt.ensure(directory, o, lambda p: export_onnx(self.decoder, p, o), profiles, o.opt_level,
                              rebuild, "decoder")
            self.engine = trt.Engine(path)
        elif backend == "fused":
            from .fused import FusedDecoder

            self.dtype = DTYPES[dtype or "float16"]
            self.module = FusedDecoder(self.decoder, self.dtype,
                                       engines=(max_rows, chunk + 2 * context) if engines else None,
                                       engine_blocks=engine_blocks,
                                       cache=Path(cache) / tag / "convolutions" if cache is not None else None)
        elif backend == "torch":
            import copy

            self.dtype = DTYPES[dtype or "float32"]
            self.module = self.decoder if self.dtype == torch.float32 else copy.deepcopy(self.decoder).to(self.dtype)
        else:
            raise ValueError(f"backend must be 'trt', 'fused' or 'torch', not {backend!r}")

    def _decode(self, z: Tensor) -> Tensor:
        """[rows, D, frames] -> [rows, samples_of(frames)] float32."""
        if self.backend != "trt":
            return self.module(z.to(self.dtype))[:, 0].float()
        z = z.contiguous()
        out = torch.empty(z.size(0), 1, self.decoder.samples_of(z.size(2)), device=z.device, dtype=torch.float32)
        self.engine.run({"z": z}, {"wave": out})
        return out[:, 0]

    @torch.no_grad()
    def __call__(self, latents: Tensor) -> Tensor:
        """Raw latents [K, T, D] (float32) -> [K, 480 T] float32; the last 13 samples are zero (the decoder gives
        480 T - 13)."""
        rows, frames, _ = latents.shape
        self.flops += 2 * rows * frames * self.per_frame
        z = latents.float().transpose(1, 2)  # [K, D, T]
        out = torch.zeros(rows, frames * HOP, device=latents.device)
        chunk = frames if frames <= self.chunk + 2 * self.context else self.chunk  # one piece when it fits
        pieces = []
        for a in range(0, frames, chunk):
            lo, hi = max(0, a - self.context), min(frames, a + chunk + self.context)
            pieces.append((a, lo, hi))
        by_length: dict[int, list] = {}
        for piece in pieces:
            by_length.setdefault(piece[2] - piece[1], []).append(piece)
        for group in by_length.values():
            jobs = [(k, piece) for piece in group for k in range(rows)]
            length = group[0][2] - group[0][1]
            step = max(1, min(self.max_rows, self.budget // length))
            for start in range(0, len(jobs), step):
                batch = jobs[start:start + step]
                wave = self._decode(torch.stack([z[k, :, lo:hi] for k, (_, lo, hi) in batch]))
                for row, (k, (a, lo, hi)) in zip(wave, batch):
                    keep = row[(a - lo) * HOP:(a - lo + min(chunk, frames - a)) * HOP]
                    out[k, a * HOP:a * HOP + keep.numel()] = keep
        return out

    @torch.no_grad()
    def many(self, latents: list[Tensor]) -> list[Tensor]:
        """Raw latents [T, D] of different lengths -> per latent [480 T] float32: what __call__ gives for each."""
        device = latents[0].device if latents else None
        outs = [torch.zeros(z.size(0) * HOP, device=device) for z in latents]
        jobs = []  # (frames of the piece, latent, first kept frame, first frame, end, kept frames)
        for k, z in enumerate(latents):
            frames = z.size(0)
            self.flops += 2 * frames * self.per_frame
            chunk = frames if frames <= self.chunk + 2 * self.context else self.chunk
            for a in range(0, frames, chunk):
                lo, hi = max(0, a - self.context), min(frames, a + chunk + self.context)
                jobs.append((hi - lo, k, a, lo, hi, min(chunk, frames - a)))
        jobs.sort(key=lambda job: -job[0])
        # Cut the pieces, longest first, into decodes, each padded to its longest piece: a decode costs about
        # `slack` frames (1.5 ms) whatever it holds and its frames cost the same in any decode, so the cut with
        # the fewest frames and decodes is the fastest. Only the fused decoder takes pieces of different lengths.
        ragged = self.backend == "fused"
        best, cut = [0] + [1 << 60] * len(jobs), [0] * (len(jobs) + 1)
        for stop in range(1, len(jobs) + 1):
            for start in range(stop - 1, -1, -1):
                longest = jobs[start][0]
                if (stop - start > max(1, min(self.max_rows, self.budget // longest))
                        or not ragged and jobs[stop - 1][0] != longest):
                    break
                cost = best[start] + self.slack + (stop - start) * longest
                if cost < best[stop]:
                    best[stop], cut[stop] = cost, start
        bounds, stop = [], len(jobs)
        while stop:
            bounds.append((cut[stop], stop))
            stop = cut[stop]
        for start, stop in reversed(bounds):
            batch = jobs[start:stop]
            longest = batch[0][0]
            z = torch.zeros(len(batch), self.latent, longest, device=device)
            for row, (length, k, _, lo, hi, _) in enumerate(batch):
                z[row, :, :length] = latents[k][lo:hi].float().T
            if batch[-1][0] < longest:  # ragged: the fused decoder keeps each row's end
                lengths = torch.tensor([job[0] for job in batch], dtype=torch.int32, device=device)
                waves = self.module(z.to(self.dtype), lengths)[:, 0].float()
            else:
                waves = self._decode(z)
            for wave, (length, k, a, lo, _, kept) in zip(waves, batch):
                keep = wave[:self.decoder.samples_of(length)][(a - lo) * HOP:(a - lo + kept) * HOP]
                outs[k][a * HOP:a * HOP + keep.numel()] = keep
        return outs
