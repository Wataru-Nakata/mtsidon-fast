"""Public API: `MTSidon.from_pretrained(...)`, then `separate(audio)` (the built-in diarizer finds the speakers)
or `restore(audio, activities=...)` (the diarization is given). `separate_batch` and `restore_batch` take several
inputs in one call and pass their speakers through the networks together."""

from __future__ import annotations

import collections
import contextlib
import copy
import itertools
import os
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from . import activity as act
from .audio import HOP, SR, frames_of, input_features, prepare, read_audio, scale_peak
from .checkpoint import DEFAULT_REPO, DIARIZER_REPO, cache_dir, digest, read_config, read_state, resolve
from .conditioner import Conditioner
from .decoder import WaveDecoder
from .modules import Bottleneck, Decoder, ReadoutHead, SpeakerKernels, fold_weight_norm

MAX_SECONDS = 120.0  # longer inputs are restored in windows
WINDOW_FRAMES = 1500  # 30 s: the length of a training example
SILENCE_SECONDS = 10
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


@dataclass
class Result:
    tracks: Tensor  # [K, N] float32 at 24 kHz, one restored speaker per row
    sample_rate: int = SR
    speakers: list = field(default_factory=list)  # per row: the diarizer's channel, or the given speaker's label
    probabilities: Tensor | None = None  # the built-in diarizer's output [t10, 8], when it ran
    activities: Tensor | None = None  # [K, T] at 20 ms: each row's target activity (inputs of at most 120 s)
    nobody_detected: bool = False  # separate(): no speaker passed the detection rule; the most active channel is given


def _w2vbert(hf_config: dict, state: dict[str, Tensor]):
    """A Wav2Vec2BertModel with the given weights, without initializing random ones first when that is possible."""
    from transformers import Wav2Vec2BertConfig, Wav2Vec2BertModel

    config = Wav2Vec2BertConfig.from_dict(copy.deepcopy(hf_config))
    try:
        with torch.device("meta"):
            model = Wav2Vec2BertModel(config)
        model.load_state_dict(state, strict=True, assign=True)
        if any(t.is_meta for t in itertools.chain(model.parameters(), model.buffers())):
            raise RuntimeError("tensors left without values")
    except (RuntimeError, NotImplementedError) as error:
        if "Missing key" in str(error) or "Unexpected key" in str(error) or "size mismatch" in str(error):
            raise
        model = Wav2Vec2BertModel(config)
        model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def plan_windows(frames: int, window: int = WINDOW_FRAMES) -> list[int]:
    """First frames of the windows covering `frames` latent frames: one every `window` frames, the last one moved
    back so that it ends at the end. Fewer frames than a window give one window at 0."""
    if frames <= window:
        return [0]
    starts = list(range(0, frames - window, window))
    if frames - window > starts[-1]:
        starts.append(frames - window)
    return starts


class MTSidon:
    """MT-Sidon for inference. Build with from_pretrained."""

    def __init__(self, directory: Path, cfg: dict, conditioner: Conditioner, decoder: WaveDecoder,
                 diarizer_options: dict, output_device: torch.device | str = "cpu"):
        self.directory, self.cfg = directory, cfg
        self.conditioner, self.decoder = conditioner, decoder
        self.device = conditioner.device
        self.output_device = torch.device(output_device)
        self.max_speakers = int(cfg.get("kernels", {}).get("max_speakers", act.MAX_SPEAKERS))
        self._diarizer_options = diarizer_options
        self._diarizer = None
        self._silence = None
        self.stages: collections.Counter | None = None  # set to a Counter to collect seconds per stage (slower)
        # A batch call restores an input of this many rows times frames (speakers x 20 ms frames) or more on
        # its own: it fills a pass by itself, and mixing its rows with other inputs' only adds padding and
        # masked kernels (8 speakers of 20 to 30 s were 2 % slower together than one by one).
        self.alone_row_frames = 8000

    @contextlib.contextmanager
    def _stage(self, name: str):
        """Time a stage into `stages`, when collecting: with a device synchronization on both sides."""
        if self.stages is None:
            yield
            return
        torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        try:
            yield
        finally:
            torch.cuda.synchronize(self.device)
            self.stages[name] += time.perf_counter() - start

    @classmethod
    def from_pretrained(cls, path_or_repo: str | os.PathLike = DEFAULT_REPO, *,
                        diarizer: str | os.PathLike = DIARIZER_REPO, device: str = "cuda",
                        dtype: str = "float16", decoder_backend: str = "fused", decoder_dtype: str | None = None,
                        diarizer_backend: str = "trt", diarizer_dtype: str = "float16", graphs: bool = True,
                        compile: bool = True, fast_kernels: bool = True, revision: str | None = None,
                        rebuild: bool = False, output_device: str = "cpu",
                        decoder_options: dict | None = None, refresh_cache: bool | None = None) -> MTSidon:
        """path_or_repo: an MT-Sidon release directory or Hugging Face repo id. diarizer: the Nemotron-3-Diarization
        .nemo file, its directory or repo id; it is loaded when separate() or diarize() first needs it.

        dtype: the precision of the conditioner pass ("float16" by default, "bfloat16", or "float32").
        decoder_backend "fused" (half-precision convolutions, most of them as one-layer TensorRT engines built on
        first use, with a fused Triton kernel per Snake activation; the default), "trt" (one TensorRT engine of the
        whole decoder, float16 by default) or "torch" (float32 by default). decoder_options: further arguments
        of mtsidon_fast.decoder.WaveDecoder, e.g. {"engines": False} for cuDNN convolutions only. diarizer_backend "trt" or "torch", diarizer_dtype "float16" (default) or "float32".
        refresh_cache: on long recordings, favor recent clean speech when all diarizer channels are in use.
        None (default) enables this with supported nemotron-diar-trt versions. True requires support.
        False reproduces the original cache. Offline and externally supplied activities are unaffected.
        graphs: replay the conditioner pass from CUDA graphs. compile: torch.compile each w2v-BERT layer.
        fast_kernels: the w2v-bert-fast attention and convolution kernels. With dtype="float32",
        decoder_backend="torch", diarizer_backend="torch", graphs=False, compile=False, fast_kernels=False the
        computation is the one of MT-Sidon's public implementation, operation by operation."""
        directory = resolve(path_or_repo, revision)
        cfg = read_config(directory)
        vae = cfg["vae"]
        width = int(cfg["conditioner"]["hf_config"]["hidden_size"])
        model = _w2vbert(cfg["conditioner"]["hf_config"], read_state(directory, "conditioner."))
        kernels = SpeakerKernels(width)
        kernels.load_state_dict(read_state(directory, "kernels."), strict=True)
        readout = ReadoutHead(width, int(cfg.get("readout", {}).get("hidden", 1280)), int(vae["latent_dim"]))
        readout.load_state_dict(read_state(directory, "readout."), strict=True)
        statistics = {name: read_state(directory, f"vae.{name}")[""] for name in ("mean", "var")}
        conditioner = Conditioner(model, kernels, readout, statistics["mean"], statistics["var"],
                                  dtype=DTYPES[dtype], device=device, graphs=graphs, compile=compile,
                                  fast_kernels=fast_kernels)
        decoder_state = fold_weight_norm(read_state(directory, "vae.decoder."))
        module = Decoder(int(vae["latent_dim"]), int(vae["decoder_channels"]), vae.get("decoder_rates", (8, 5, 4, 3)))
        module.load_state_dict(decoder_state, strict=True)
        decoder = WaveDecoder(module.to(device), backend=decoder_backend, dtype=decoder_dtype, cache=cache_dir(),
                              tag=f"decoder-{digest(decoder_state)}", rebuild=rebuild, **(decoder_options or {}))
        options = {"path": diarizer, "backend": diarizer_backend, "dtype": diarizer_dtype, "device": device,
                   "cache": cache_dir(), "rebuild": rebuild, "refresh_cache": refresh_cache}
        return cls(directory, cfg, conditioner, decoder, options, output_device)

    # ---- the diarizer ----

    @property
    def diarizer(self):
        if self._diarizer is None:
            from .diarizer import Diarizer

            self._diarizer = Diarizer(**self._diarizer_options)
        return self._diarizer

    def _prepare(self, audio, sample_rate: int | None) -> Tensor:
        if isinstance(audio, (str, os.PathLike)):
            audio, sample_rate = read_audio(audio)
        if sample_rate is None:
            raise ValueError("sample_rate is needed for audio given as an array")
        if isinstance(audio, np.ndarray):
            audio = torch.from_numpy(audio)
        if audio.numel() == 0:
            raise ValueError("the input is empty")
        return prepare(audio, int(sample_rate), self.device)

    @torch.no_grad()
    def diarize(self, audio, sample_rate: int | None = None) -> Tensor:
        """Speaker probabilities [t10, 8] at 10 ms, as separate() computes them: one offline pass for inputs of at
        most 120 s, one streaming pass for longer ones."""
        wave = self._prepare(audio, sample_rate)
        if wave.numel() <= MAX_SECONDS * SR:
            return self.diarizer.offline(wave).to(self.output_device)
        return self.diarizer.streaming(wave[:wave.numel() // HOP * HOP]).to(self.output_device)

    def _out(self, tensor: Tensor) -> Tensor:
        """`tensor` on the output device. A large result goes to the CPU through page-locked memory, which is
        several times faster than a copy to pageable memory (the result then lives in page-locked memory)."""
        if self.output_device.type != "cpu" or not tensor.is_cuda or tensor.numel() < 2**20:
            return tensor.to(self.output_device)
        return torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True).copy_(tensor)

    def _finite(self, latents: Tensor) -> Tensor:
        if not bool(torch.isfinite(latents).all()):
            raise FloatingPointError(f"the conditioner pass overflowed in {self.conditioner.dtype}; "
                                     "load the model with dtype='bfloat16' or 'float32'")
        return latents

    # ---- one pass: inputs of at most 120 s ----

    def _restore_once(self, wave: Tensor, target: Tensor, background: Tensor) -> Tensor:
        """wave [N] prepared, activities [K, T] -> tracks [K, N]."""
        rows = target.size(0)
        if rows == 0:
            return torch.zeros(0, wave.numel(), device=self.device)
        with self._stage("features"):
            features = input_features(wave[None])
        with self._stage("conditioner"):
            latents = self._finite(self.conditioner(features.expand(rows, -1, -1), target, background))
        with self._stage("decoder"):
            waves = self.decoder(latents)
        samples = wave.numel()
        if waves.size(-1) >= samples:
            return waves[:, :samples]
        return torch.nn.functional.pad(waves, (0, samples - waves.size(-1)))

    def _restore_many(self, items: list[tuple[Tensor, Tensor, Tensor]]) -> list[Tensor]:
        """_restore_once for several inputs, each (wave [N], target [K, T], background [K, T]): the rows of all
        of them through the conditioner and the decoder together, in passes of rows of similar length."""
        if not self.conditioner.graphs:  # nothing is padded without graphs: one input at a time
            return [self._restore_once(*item) for item in items]
        alone = {i for i, (_, target, _) in enumerate(items) if target.numel() >= self.alone_row_frames}
        if alone:
            together = self._restore_many([item for i, item in enumerate(items) if i not in alone]) \
                if len(alone) < len(items) else []
            together = iter(together)
            return [self._restore_once(*item) if i in alone else next(together) for i, item in enumerate(items)]
        with self._stage("features"):
            features = [input_features(wave[None])[0] for wave, _, _ in items]
        rows = [(i, t, b) for i, (_, target, background) in enumerate(items) for t, b in zip(target, background)]
        if not rows:
            return [torch.zeros(0, wave.numel(), device=self.device) for wave, _, _ in items]
        with self._stage("conditioner"):
            latents = self.conditioner.many(features, rows)
            self._finite(torch.stack([latent.sum() for latent in latents]))
        with self._stage("decoder"):
            waves = self.decoder.many(latents)
        out, at = [], 0
        for wave, target, _ in items:
            samples, count = wave.numel(), target.size(0)
            tracks = torch.zeros(count, samples, device=self.device)
            for k in range(count):
                keep = waves[at + k][:samples]
                tracks[k, :keep.numel()] = keep
            at += count
            out.append(tracks)
        return out

    # ---- windows: longer inputs ----

    @torch.no_grad()
    def silence_latent(self) -> Tensor:
        """[D] the raw latent of digital silence, used where no window restored a speaker: the mean over the
        interior frames of a 10 s zero waveform through the SSL-VAE encoder, with the posterior draws of MT-Sidon's
        public implementation (a generator seeded from "silence:10" on the device)."""
        if self._silence is None:
            vae = self.cfg["vae"]
            model = _w2vbert(vae["hf_config"], read_state(self.directory, "vae.ssl_model.")).to(self.device)
            bottleneck = Bottleneck(int(vae["input_dim"]), int(vae["hidden_dim"]), int(vae["latent_dim"]))
            bottleneck.load_state_dict(read_state(self.directory, "vae.bottleneck."), strict=True)
            bottleneck.eval().requires_grad_(False).to(self.device)
            features = input_features(torch.zeros(1, SILENCE_SECONDS * SR, device=self.device))
            hidden = model(input_features=features, attention_mask=None).last_hidden_state
            mu, logvar = bottleneck(hidden)
            generator = torch.Generator(device=self.device).manual_seed(zlib.crc32(f"silence:{SILENCE_SECONDS}".encode()))
            eps = torch.randn(mu.shape, generator=generator, device=self.device, dtype=torch.float32)
            z = mu.float() + torch.exp(0.5 * logvar.float()) * eps
            count = z.size(1)
            self._silence = z[0, count // 10:count - count // 10].mean(0)
        return self._silence

    def _restore_windows(self, wave: Tensor, starts: list[int], rows: list[tuple[int, object, Tensor, Tensor]]
                         ) -> dict[object, Tensor]:
        """wave [N] (whole frames), the windows' first frames and the rows to restore, each (window index, speaker
        key, target [W], background [W]) -> speaker key -> track [N]. Every window is scaled to a peak of 0.9 and
        restored on its own; a speaker's latents are joined on the timeline (a frame comes from the window that
        owns it, overlaps split at their middles, else from any window that restored the speaker there, else it is
        the silence latent) and decoded."""
        frames = wave.numel() // HOP
        size = min(WINDOW_FRAMES, frames)
        latents: dict[tuple[int, object], Tensor] = {}
        order = sorted(range(len(rows)), key=lambda i: rows[i][0])
        step = self.conditioner.rows_for(size)
        cached: dict[int, Tensor] = {}
        for a in range(0, len(order), step):
            batch = [rows[i] for i in order[a:a + step]]
            needed = sorted({w for w, _, _, _ in batch})
            missing = [w for w in needed if w not in cached]
            if missing:
                with self._stage("features"):
                    pieces = torch.stack([wave[starts[w] * HOP:(starts[w] + size) * HOP] for w in missing])
                    for w, feature in zip(missing, input_features(scale_peak(pieces))):
                        cached[w] = feature
            for w in [w for w in cached if w < needed[0]]:
                del cached[w]
            with self._stage("conditioner"):
                out = self.conditioner(torch.stack([cached[w] for w, _, _, _ in batch]),
                                       torch.stack([t for _, _, t, _ in batch]),
                                       torch.stack([b for _, _, _, b in batch]))
                out = self._finite(out)
            for (w, key, _, _), latent in zip(batch, out):
                latents[(w, key)] = latent
        bounds = []
        for k, start in enumerate(starts):
            lo = 0 if k == 0 else (start + starts[k - 1] + size) // 2
            hi = frames if k + 1 == len(starts) else (starts[k + 1] + start + size) // 2
            bounds.append((lo, hi))
        keys = list(dict.fromkeys(key for _, key, _, _ in rows))
        joined = []
        join = contextlib.ExitStack()
        join.enter_context(self._stage("join"))
        for key in keys:
            z = torch.zeros(frames, self.decoder.latent, device=self.device)
            have = torch.zeros(frames, dtype=torch.bool, device=self.device)
            owned = torch.zeros(frames, dtype=torch.bool, device=self.device)
            for w, start in enumerate(starts):
                if (w, key) not in latents:
                    continue
                row = latents[(w, key)]
                lo, hi = bounds[w]
                span = torch.arange(start, start + row.size(0), device=self.device)
                own = (span >= lo) & (span < hi)
                z[span[own]] = row[own]
                owned[span[own]] = True
                spare = ~owned[span] & ~have[span]
                z[span[spare]] = row[spare]
                have[span] = True
            if not bool(have.all()):
                z = torch.where(have[:, None], z, self.silence_latent()[None])
            joined.append(z)
        join.close()
        if not joined:
            return {}
        with self._stage("decoder"):
            tracks = self.decoder(torch.stack(joined))
        return dict(zip(keys, tracks))

    # ---- the entry points ----

    def _select(self, probabilities: Tensor, samples: int, speakers: int | None):
        """The rows of a one-pass input from the diarizer's probabilities: (target, background, channels, whether
        nobody was detected). separate() documents the rule."""
        frames = frames_of(samples)
        if speakers:
            return (*act.top_activity(probabilities, speakers, frames), False)
        target, background, channels = act.detected_activity(probabilities, frames, limit=self.max_speakers)
        if channels.numel():
            return target, background, channels, False
        return (*act.most_active(probabilities, frames), True)

    @staticmethod
    def _each(value, count: int, name: str) -> list:
        """A per-input argument: one value for every input, or a list with one per input."""
        if isinstance(value, (list, tuple)):
            if len(value) != count:
                raise ValueError(f"{name} must have one entry per input")
            return list(value)
        return [value] * count

    @torch.no_grad()
    def separate_batch(self, audios, sample_rates=None, speakers=None) -> list[Result]:
        """separate() for several inputs: a list of Results, one per input, in order.

        audios: a list of files or sample arrays; sample_rates and speakers: one value for all, or a list with one
        per input. The inputs of at most 120 s are diarized together and their speakers restored together, in
        passes of rows of similar length, so many short inputs cost much less than as many calls. Each result is
        the one separate() gives for that input alone, to the rounding of the pass (in float32 the two agree to
        about 1e-3 of the signal; the selected speakers are the same unless a probability lies within rounding
        of the detection rule). Longer inputs are restored one at a time, as separate() does."""
        count = len(audios)
        rates, known = self._each(sample_rates, count, "sample_rates"), self._each(speakers, count, "speakers")
        if any(k is not None and k < 1 for k in known):
            raise ValueError("speakers must be positive")
        with self._stage("prepare"):
            waves = [self._prepare(audio, rate) for audio, rate in zip(audios, rates)]
        results: list = [None] * count
        short = [i for i, wave in enumerate(waves) if wave.numel() <= MAX_SECONDS * SR]
        for i in set(range(count)) - set(short):
            results[i] = self.separate(audios[i], rates[i], known[i])
        if not short:
            return results
        with self._stage("diarizer"):
            if self.conditioner.graphs:
                probabilities = self.diarizer.offline_many([waves[i] for i in short])
            else:
                probabilities = [self.diarizer.offline(waves[i]) for i in short]
        with self._stage("activities"):
            chosen = [self._select(p, waves[i].numel(), known[i]) for i, p in zip(short, probabilities)]
        tracks = self._restore_many([(waves[i], target, background)
                                     for i, (target, background, _, _) in zip(short, chosen)])
        with self._stage("output"):
            for i, p, (target, _, channels, nobody), track in zip(short, probabilities, chosen, tracks):
                results[i] = Result(self._out(track), SR, channels.tolist(), p.to(self.output_device),
                                    target.to(self.output_device), nobody)
        return results

    @torch.no_grad()
    def separate(self, audio, sample_rate: int | None = None, speakers: int | None = None) -> Result:
        """Restore the speakers the built-in diarizer finds.

        audio: a file, or samples [N] / [channels, N] (numpy or torch) with their sample_rate. Inputs of at most
        120 s take one pass: the detected speakers (more than 1 s of activity above 0.5; the four most active if
        more) in order of arrival, or, with speakers=N, the N most active channels whatever their amount of
        speech. If nobody is detected the most active channel is restored (nobody_detected). Longer inputs are
        restored in 30 s windows, each window its detected speakers, a diarizer channel naming one speaker over
        the recording; the result is cut to whole 20 ms frames and can have no track."""
        with self._stage("prepare"):
            wave = self._prepare(audio, sample_rate)
        if speakers is not None and speakers < 1:
            raise ValueError("speakers must be positive")
        if wave.numel() <= MAX_SECONDS * SR:
            with self._stage("diarizer"):
                probabilities = self.diarizer.offline(wave)
            with self._stage("activities"):
                target, background, channels, nobody = self._select(probabilities, wave.numel(), speakers)
            tracks = self._restore_once(wave, target, background)
            with self._stage("output"):
                return Result(self._out(tracks), SR, channels.tolist(),
                              probabilities.to(self.output_device), target.to(self.output_device), nobody)
        if speakers:
            raise ValueError(f"a known speaker count is for inputs of at most {MAX_SECONDS:g} s")
        wave = wave[:wave.numel() // HOP * HOP]
        with self._stage("diarizer"):
            probabilities = self.diarizer.streaming(wave)
        starts = plan_windows(wave.numel() // HOP)
        rows = []
        with self._stage("activities"):
            for w, start in enumerate(starts):
                window = probabilities[2 * start:2 * (start + WINDOW_FRAMES)]
                target, background, channels = act.detected_activity(window, WINDOW_FRAMES, limit=self.max_speakers)
                rows += [(w, int(c), t, b) for c, t, b in zip(channels.tolist(), target, background)]
        tracks = self._restore_windows(wave, starts, rows)

        def onset(channel: int) -> tuple[int, int]:
            above = (probabilities[:, channel] > 0.5).nonzero()
            return (int(above[0]) if above.numel() else probabilities.size(0), channel)

        with self._stage("output"):
            channels = sorted(tracks, key=onset)
            stacked = torch.stack([tracks[c] for c in channels]) if channels else \
                torch.zeros(0, wave.numel(), device=self.device)
            return Result(self._out(stacked), SR, channels, probabilities.to(self.output_device))

    def _given(self, audio, sample_rate, activities, frame_seconds, segments, speakers, others):
        """restore()'s arguments -> (wave, target [K, T], background [K, T], labels, whether it is a long input)."""
        wave = self._prepare(audio, sample_rate)
        long = wave.numel() > MAX_SECONDS * SR
        if long:
            wave = wave[:wave.numel() // HOP * HOP]
        frames = wave.numel() // HOP if long else frames_of(wave.numel())
        if (activities is None) == (segments is None):
            raise ValueError("give either activities or segments")
        if segments is not None:
            target, labels = act.from_segments(segments, frames, speakers, self.device)
        else:
            target = act.to_frames(torch.as_tensor(activities, device=self.device), frame_seconds, frames)
            labels = list(range(target.size(0))) if speakers is None else list(speakers)
            if target.ndim != 2 or len(labels) != target.size(0):
                raise ValueError("activities must be [speakers, frames], with one label per row")
        rest = None if others is None else \
            act.to_frames(torch.as_tensor(others, device=self.device), frame_seconds, frames)
        background = act.backgrounds(target, rest)
        return wave, target, background, labels, long

    @torch.no_grad()
    def restore(self, audio, sample_rate: int | None = None, activities=None, *, frame_seconds: float = HOP / SR,
                segments=None, speakers: list | None = None, others=None) -> Result:
        """Restore speakers whose activity is given; the built-in diarizer is not used (nor loaded).

        Give either activities, [K, t] values in [0, 1] (numpy or torch; binary or soft) with one row per speaker
        and one column every frame_seconds (20 ms by default, the model's frames; 10 ms and other periods are
        converted), or segments, an iterable of (start seconds, end seconds, speaker label), e.g.
        mtsidon_fast.read_rttm(path), with speakers optionally choosing and ordering the labels to restore. Every
        given speaker is restored, one row each; a speaker's background is the maximum over the other given
        speakers and over `others` ([M, t] activities of speakers that are present but not to be restored).

        Inputs of at most 120 s take one pass. Longer inputs are restored in 30 s windows: a speaker is restored
        in the windows where its activity exceeds 0.5 somewhere and is silent elsewhere (the result is cut to whole
        20 ms frames)."""
        wave, target, background, labels, long = self._given(audio, sample_rate, activities, frame_seconds,
                                                             segments, speakers, others)
        frames = target.size(1)
        if not long:
            tracks = self._restore_once(wave, target, background)
            return Result(self._out(tracks), SR, labels, None, target.to(self.output_device))
        starts = plan_windows(frames)
        rows = []
        for w, start in enumerate(starts):
            span = slice(start, start + WINDOW_FRAMES)
            rows += [(w, k, target[k, span], background[k, span]) for k in range(target.size(0))
                     if bool((target[k, span] > 0.5).any())]
        tracks = self._restore_windows(wave, starts, rows)
        silent = None
        out = []
        for k in range(target.size(0)):
            if k in tracks:
                out.append(tracks[k])
            else:  # never active: the decoded silence latent
                if silent is None:
                    silent = self.decoder(self.silence_latent()[None, None].expand(1, frames, -1))[0]
                out.append(silent)
        stacked = torch.stack(out) if out else torch.zeros(0, wave.numel(), device=self.device)
        return Result(self._out(stacked), SR, labels, None, target.to(self.output_device))

    @torch.no_grad()
    def restore_batch(self, audios, sample_rates=None, activities=None, *, frame_seconds: float = HOP / SR,
                      segments=None, speakers=None, others=None) -> list[Result]:
        """restore() for several inputs: a list of Results, one per input, in order.

        audios: a list of files or sample arrays. activities or segments: a list with one entry per input, each as
        restore() takes it. sample_rates: one value for all or a list; speakers and others: None, or a list with
        one entry per input (an entry may be None). The inputs of at most 120 s are restored together, as
        separate_batch does; longer ones one at a time."""
        count = len(audios)
        if (activities is None) == (segments is None):
            raise ValueError("give either activities or segments")
        for name, value in (("activities", activities), ("segments", segments), ("speakers", speakers),
                            ("others", others)):
            if value is not None and len(value) != count:
                raise ValueError(f"{name} must have one entry per input")
        rates = self._each(sample_rates, count, "sample_rates")

        def entry(value, i):
            return None if value is None else value[i]

        results: list = [None] * count
        short = []
        for i, audio in enumerate(audios):
            given = self._given(audio, rates[i], entry(activities, i), frame_seconds, entry(segments, i),
                                entry(speakers, i), entry(others, i))
            if given[4]:
                results[i] = self.restore(audio, rates[i], entry(activities, i), frame_seconds=frame_seconds,
                                          segments=entry(segments, i), speakers=entry(speakers, i),
                                          others=entry(others, i))
            else:
                short.append((i, given))
        tracks = self._restore_many([(wave, target, background) for _, (wave, target, background, _, _) in short])
        for (i, (_, target, _, labels, _)), track in zip(short, tracks):
            results[i] = Result(self._out(track), SR, labels, None, target.to(self.output_device))
        return results
