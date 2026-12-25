"""The frozen Sortformer diarizer (nvidia/Nemotron-3-Diarization) as MT-Sidon uses it.

Inputs of at most 120 s take one offline pass: the whole input through the encoder at once, as in MT-Sidon's
training. Longer recordings take one streaming pass (nemotron_diar_trt's pipeline with its default settings), in
which a channel keeps its speaker over the recording. Both give eight channels of speaker probabilities at 10 ms.

The model, its loader, the streaming loop and the TensorRT encoder are nemotron_diar_trt's
(https://github.com/Wataru-Nakata/nemotron-diar-trt); the offline pass uses an encoder engine of its own, built
for sequences of up to 120 s.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import torch
from torch import Tensor

from .audio import FEATURE_RATE, SR, resample, scale_peak

OFFLINE_FRAMES = 1504  # encoder frames (80 ms) of the longest offline input, 120 s, rounded up
BATCH_ROWS = 16  # offline_many: the most inputs in one encoder pass
BATCH_FRAMES = 8192  # and the most encoder frames in it, padding included
ROW_BUCKETS = (1, 2, 4, 8, 16)  # an encoder pass is padded to one of these row counts
# ... and a pass of several inputs to one of these lengths: a shape's first pass costs TensorRT far more than the
# padding does, and a corpus must not meet new shapes for long
BATCH_GRID = (32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, OFFLINE_FRAMES)


def grid(frames: int) -> int:
    """The length an engine pass of up to `frames` encoder frames is padded to (the padding is masked): a
    limited set of lengths, so that the shapes of earlier inputs come back."""
    step = 16 if frames <= 256 else 32 if frames <= 512 else 64 if frames <= 1024 else 128
    return min(OFFLINE_FRAMES, step * -(-frames // step))


def batch_grid(frames: int) -> int:
    """grid() for a pass of several inputs: BATCH_GRID."""
    return next(length for length in BATCH_GRID if length >= frames)


class Diarizer:
    """backend "trt": TensorRT encoders in `dtype` (float32 by default: the probabilities then agree with the
    PyTorch model's to rounding; float16 is faster and less exact). backend "torch": the PyTorch model in fp32."""

    def __init__(self, path: str | Path, *, backend: str = "trt", dtype: str = "float32",
                 device: torch.device | str = "cuda", cache: Path | None = None, rebuild: bool = False,
                 refresh_cache: bool | None = None):
        from nemotron_diar_trt.checkpoint import load_model, resolve_nemo

        if backend not in ("trt", "torch"):
            raise ValueError(f"backend must be 'trt' or 'torch', not {backend!r}")
        self.path = resolve_nemo(path)
        self.model = load_model(self.path, device=device)
        self.backend, self.dtype, self.cache, self.rebuild = backend, dtype, cache, rebuild
        self.device = torch.device(device)
        self.refresh_cache = refresh_cache
        self._offline = None
        self._batched = None
        self._streaming = None

    @property
    def tag(self) -> str:
        return f"{self.path.stem}-{self.path.stat().st_size}"

    def _offline_encoder(self):
        if self._offline is None:
            from nemotron_diar_trt.trt import BuildOptions, TrtEncoder, ensure_engine

            head = self.dtype != "float32"  # float32: the head in PyTorch, as nemotron_diar_trt runs it
            options = BuildOptions(dtype=self.dtype, head=head, max_len=OFFLINE_FRAMES, opt_len=OFFLINE_FRAMES // 4)
            engine = ensure_engine(self.model, self.tag, options, Path(self.cache) / "diarizer", self.rebuild)
            cfg = self.model.cfg
            self._offline = TrtEncoder(engine, cfg.upsample, cfg.n_spk, None if head else self.model.head)
        return self._offline

    def _pre_encode(self, wave: Tensor) -> Tensor:
        """A prepared waveform [N] at 24 kHz (at most 120 s) -> the encoder's input [1, t, d]."""
        model = self.model
        wave16 = resample(wave.to(self.device)[None], SR, FEATURE_RATE, double=True)
        lengths = torch.full((1,), wave16.size(-1), device=self.device)
        features, seq_len = model.frontend(wave16, lengths)
        features = features[:, :, :int(seq_len[0])].transpose(1, 2)
        pre = model.encoder.pre_encode(features)
        if pre.size(1) > OFFLINE_FRAMES:
            raise ValueError("the offline pass takes inputs of at most 120 s")
        return pre

    def _run(self, encoder, pres: list[Tensor], lengths_grid=grid) -> list[Tensor]:
        """The engine on pre-encoded inputs [1, t, d] in one pass -> per input, probabilities [t10, n_spk].

        The inputs are padded to `lengths_grid` of the longest and to a row count of ROW_BUCKETS, the padding masked, and
        the pass runs through an execution context kept for that shape: TensorRT spends several milliseconds on
        a context whose input shape changed, more than the pass itself takes, and inputs rarely repeat a length.
        (`contexts` and `graph_mode` are how nemotron_diar_trt's TrtEncoder gives a CUDA graph a context of its
        own; here they give one to a shape.)"""
        frames = [pre.size(1) for pre in pres]
        rows = next(size for size in ROW_BUCKETS if size >= len(pres))
        seq = pres[0].new_zeros(rows, lengths_grid(max(frames)), pres[0].size(2))
        for row, pre in enumerate(pres):
            seq[row, :pre.size(1)] = pre[0]
        lengths = torch.full((rows,), seq.size(1), dtype=torch.int32, device=seq.device)  # unused rows: whole
        lengths[:len(pres)] = torch.tensor(frames, dtype=torch.int32, device=seq.device)
        encoder.graph_mode = tuple(seq.shape[:2])  # few lengths and row counts: every context is kept
        try:
            probabilities = encoder(seq, lengths)
        finally:
            encoder.graph_mode = None
        upsample = self.model.cfg.upsample
        return [probabilities[row, :t * upsample].float() for row, t in enumerate(frames)]

    @torch.no_grad()
    def offline(self, wave: Tensor) -> Tensor:
        """A prepared waveform [N] at 24 kHz (at most 120 s) -> probabilities [t10, n_spk] (float32)."""
        pre = self._pre_encode(wave)
        if self.backend == "trt":
            return self._run(self._offline_encoder(), [pre])[0]
        return self.model.head(self.model.encoder(pre))[0].float()

    def _batched_encoder(self):
        if self._batched is None:
            from nemotron_diar_trt.trt import BuildOptions, TrtEncoder, ensure_engine

            head = self.dtype != "float32"  # as the offline engine
            options = BuildOptions(dtype=self.dtype, head=head, max_batch=BATCH_ROWS, max_len=OFFLINE_FRAMES,
                                   opt_len=OFFLINE_FRAMES // 4)
            engine = ensure_engine(self.model, self.tag, options, Path(self.cache) / "diarizer", self.rebuild)
            cfg = self.model.cfg
            self._batched = TrtEncoder(engine, cfg.upsample, cfg.n_spk, None if head else self.model.head)
        return self._batched

    @torch.no_grad()
    def offline_many(self, waves: list[Tensor]) -> list[Tensor]:
        """offline() for several inputs: each input's front end alone, then the encoder on the inputs together,
        longest first, 16 to a pass (fewer when they are long), the shorter ones padded and their padding masked.
        With backend "trt" this uses an engine of its own, built on first use, and shapes from a short list
        (BATCH_GRID): row counts and lengths that the next call brings again."""
        pres = [self._pre_encode(wave) for wave in waves]
        order = sorted(range(len(pres)), key=lambda i: -pres[i].size(1))
        out: list = [None] * len(pres)
        upsample = self.model.cfg.upsample
        start = 0
        while start < len(order):
            longest = batch_grid(pres[order[start]].size(1))
            most = max(size for size in ROW_BUCKETS if size <= max(1, min(BATCH_ROWS, BATCH_FRAMES // longest)))
            stop = min(len(order), start + most)
            batch = order[start:stop]
            if self.backend == "trt" and len(batch) > 1:
                results = self._run(self._batched_encoder(), [pres[i] for i in batch], batch_grid)
            elif self.backend == "trt":
                results = self._run(self._offline_encoder(), [pres[i] for i in batch])
            else:
                seq = pres[batch[0]].new_zeros(len(batch), pres[batch[0]].size(1), pres[batch[0]].size(2))
                for row, i in enumerate(batch):
                    seq[row, :pres[i].size(1)] = pres[i][0]
                lengths = torch.tensor([pres[i].size(1) for i in batch], dtype=torch.int32, device=self.device)
                probabilities = self.model.head(self.model.encoder(seq, lengths), lengths)
                results = [probabilities[row, :pres[i].size(1) * upsample].float() for row, i in enumerate(batch)]
            for i, result in zip(batch, results):
                out[i] = result
            start = stop
        return out

    def _streamer(self):
        if self._streaming is None:
            from nemotron_diar_trt.api import Diarizer as Streaming
            from nemotron_diar_trt.config import StreamingConfig
            from nemotron_diar_trt.trt import BuildOptions, TrtEncoder, ensure_engine, max_seq_len

            if hasattr(StreamingConfig, "refresh_cache"):
                streaming = StreamingConfig(refresh_cache=self.refresh_cache is not False)
            else:
                # An existing lockfile may still pin the original streaming implementation.
                if self.refresh_cache is True:
                    raise RuntimeError("refresh_cache=True requires nemotron-diar-trt with cache refresh support")
                if self.refresh_cache is None:
                    warnings.warn("Using the original speaker cache. Upgrade nemotron-diar-trt to enable "
                                  "refresh on long recordings.", RuntimeWarning, stacklevel=2)
                streaming = StreamingConfig()
            encode, longest = None, max_seq_len(streaming)
            if self.backend == "trt":
                head = self.dtype != "float32"
                options = BuildOptions(dtype=self.dtype, head=head, max_len=longest, opt_len=longest)
                engine = ensure_engine(self.model, self.tag, options, Path(self.cache) / "diarizer", self.rebuild)
                cfg = self.model.cfg
                encode = TrtEncoder(engine, cfg.upsample, cfg.n_spk, None if head else self.model.head)
            self._streaming = Streaming(self.model, streaming, encode, False, True,
                                        longest if self.backend == "trt" else None)
        return self._streaming

    @torch.no_grad()
    def streaming(self, wave: Tensor) -> Tensor:
        """A prepared waveform [N] at 24 kHz of any length -> probabilities [t10, n_spk] (float32, on the device).
        The 16 kHz signal is scaled to a peak of 0.9, as MT-Sidon's public inference does for long recordings."""
        wave16 = scale_peak(resample(wave.to(self.device).float(), SR, FEATURE_RATE))
        streamer = self._streamer()
        if wave16.is_cuda:
            # The streaming diarizer works on a CUDA stream of its own, which does not wait for this one: it
            # would read the waveform before the resampling has written it (seen on recordings of half an
            # hour and more as wrong activities for the first 600 s, the first piece of its features).
            torch.cuda.current_stream(wave16.device).synchronize()
        return torch.from_numpy(streamer.probabilities(wave16)).to(self.device)
