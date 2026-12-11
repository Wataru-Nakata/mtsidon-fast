"""The frozen Sortformer diarizer (nvidia/Nemotron-3-Diarization) as MT-Sidon uses it.

Inputs of at most 120 s take one offline pass: the whole input through the encoder at once, as in MT-Sidon's
training. Longer recordings take one streaming pass (nemotron_diar_trt's pipeline with its default settings), in
which a channel keeps its speaker over the recording. Both give eight channels of speaker probabilities at 10 ms.

The model, its loader, the streaming loop and the TensorRT encoder are nemotron_diar_trt's
(https://github.com/Wataru-Nakata/nemotron-diar-trt); the offline pass uses an encoder engine of its own, built
for sequences of up to 120 s.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from .audio import FEATURE_RATE, SR, resample, scale_peak

OFFLINE_FRAMES = 1504  # encoder frames (80 ms) of the longest offline input, 120 s, rounded up
BATCH_ROWS = 16  # offline_many: the most inputs in one encoder pass
BATCH_FRAMES = 3008  # and the most encoder frames in it, padding included


class Diarizer:
    """backend "trt": TensorRT encoders in `dtype` (float32 by default: the probabilities then agree with the
    PyTorch model's to rounding; float16 is faster and less exact). backend "torch": the PyTorch model in fp32."""

    def __init__(self, path: str | Path, *, backend: str = "trt", dtype: str = "float32",
                 device: torch.device | str = "cuda", cache: Path | None = None, rebuild: bool = False):
        from nemotron_diar_trt.checkpoint import load_model, resolve_nemo

        if backend not in ("trt", "torch"):
            raise ValueError(f"backend must be 'trt' or 'torch', not {backend!r}")
        self.path = resolve_nemo(path)
        self.model = load_model(self.path, device=device)
        self.backend, self.dtype, self.cache, self.rebuild = backend, dtype, cache, rebuild
        self.device = torch.device(device)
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

    @torch.no_grad()
    def offline(self, wave: Tensor) -> Tensor:
        """A prepared waveform [N] at 24 kHz (at most 120 s) -> probabilities [t10, n_spk] (float32)."""
        pre = self._pre_encode(wave)
        if self.backend == "trt":
            return self._offline_encoder()(pre)[0].float()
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
    def offline_many(self, waves: list[Tensor], slack: int = 12) -> list[Tensor]:
        """offline() for several inputs: each input's front end alone, then the encoder on inputs of similar
        length together (at most `slack` encoder frames or a fifth shorter), the shorter ones padded and their
        padding masked. With backend "trt" this uses an engine of its own (up to 16 inputs), built on first
        use."""
        pres = [self._pre_encode(wave) for wave in waves]
        order = sorted(range(len(pres)), key=lambda i: -pres[i].size(1))
        out: list = [None] * len(pres)
        upsample = self.model.cfg.upsample
        start = 0
        while start < len(order):
            longest = pres[order[start]].size(1)
            most = max(1, min(BATCH_ROWS, BATCH_FRAMES // longest))
            stop = start + 1
            while (stop < len(order) and stop - start < most
                   and longest - pres[order[stop]].size(1) <= max(slack, longest // 5)):
                stop += 1
            batch = order[start:stop]
            seq = pres[batch[0]].new_zeros(len(batch), longest, pres[batch[0]].size(2))
            for row, i in enumerate(batch):
                seq[row, :pres[i].size(1)] = pres[i][0]
            lengths = torch.tensor([pres[i].size(1) for i in batch], dtype=torch.int32, device=self.device)
            if self.backend == "trt":
                probabilities = self._batched_encoder()(seq, lengths)
            else:
                probabilities = self.model.head(self.model.encoder(seq, lengths), lengths)
            for row, i in enumerate(batch):
                out[i] = probabilities[row, :pres[i].size(1) * upsample].float()
            start = stop
        return out

    def _streamer(self):
        if self._streaming is None:
            from nemotron_diar_trt.api import Diarizer as Streaming
            from nemotron_diar_trt.config import StreamingConfig
            from nemotron_diar_trt.trt import BuildOptions, TrtEncoder, ensure_engine, max_seq_len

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
        return torch.from_numpy(self._streamer().probabilities(wave16)).to(self.device)
