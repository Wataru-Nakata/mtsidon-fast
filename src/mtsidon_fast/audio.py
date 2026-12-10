"""Input preparation and the w2v-BERT 2.0 input features, as MT-Sidon was trained with them.

An input is mixed to mono, scaled to a peak of 0.9 and resampled to 24 kHz (prepare). The model's input
features are computed from that signal resampled to 16 kHz: 80-bin Kaldi log-mel filter banks (25 ms povey
windows every 10 ms, DC removal, 0.97 pre-emphasis, 512-point power spectrum, 20 Hz to Nyquist) after 160 samples
of zero padding on each side, each bin normalized over the input, and pairs of frames stacked into 160-dim
vectors: one frame per 480 samples at 24 kHz.

The resampling is torchaudio's windowed-sinc interpolation (lowpass width 6, roll-off 0.99, Hann window), written
out here so that the package needs no torchaudio. torchaudio builds the kernel in the waveform's dtype in
``functional.resample`` and in float64 in ``transforms.Resample``; MT-Sidon's inference uses the first to bring
the input to 24 kHz and the second for the 16 kHz signals, so both are kept (``double``).
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

SR = 24000  # the model's waveforms
HOP = 480  # 24 kHz samples per latent frame (20 ms)
FEATURE_RATE = 16000
PEAK = 0.9

_CACHE: dict = {}


def _cached(key, build):
    if key not in _CACHE:
        _CACHE[key] = build()
    return _CACHE[key]


def read_audio(path: str | os.PathLike) -> tuple[Tensor, int]:
    """An audio file -> ([channels, samples] float32, its sample rate)."""
    import soundfile as sf

    wave, rate = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(np.ascontiguousarray(wave.T)), rate


def sinc_kernel(orig: int, new: int, double: bool = False) -> tuple[Tensor, int]:
    """The resampling kernel [new / g, 1, taps] (float32, CPU) and its half width, g = gcd(orig, new)."""
    g = math.gcd(orig, new)
    orig, new = orig // g, new // g
    width_scale, rolloff = 6, 0.99
    base = min(orig, new) * rolloff
    width = math.ceil(width_scale * orig / base)
    dtype = torch.float64 if double else torch.float32
    idx = torch.arange(-width, width + orig, dtype=dtype)[None, None] / orig
    t = torch.arange(0, -new, -1, dtype=None if double else dtype)[:, None, None] / new + idx
    t = t * base
    t = t.clamp_(-width_scale, width_scale)
    window = torch.cos(t * math.pi / width_scale / 2) ** 2
    t = t * math.pi
    scale = base / orig
    kernel = torch.where(t == 0, torch.tensor(1.0).to(t), t.sin() / t)
    kernel = kernel * window * scale
    return kernel.to(torch.float32), width


def resampled_length(samples: int, orig: int, new: int) -> int:
    """Samples after resampling: ceil(samples * new / orig), rounded as torchaudio rounds it (in float32, so that
    very long inputs get the same length as there)."""
    g = math.gcd(orig, new)
    return int(torch.ceil(torch.as_tensor((new // g) * samples / (orig // g))))


def resample(wave: Tensor, orig: int, new: int, double: bool = False) -> Tensor:
    """[..., N] at `orig` Hz -> [..., ceil(N * new / orig)] at `new` Hz, on the waveform's device."""
    if orig == new:
        return wave
    kernel, width = _cached(("resample", orig, new, double, wave.device),
                            lambda: tuple(x.to(wave.device) if isinstance(x, Tensor) else x
                                          for x in sinc_kernel(orig, new, double)))
    step = orig // math.gcd(orig, new)
    shape = wave.shape
    flat = wave.reshape(-1, shape[-1]).float()
    out = F.conv1d(F.pad(flat, (width, width + step))[:, None], kernel, stride=step)
    out = out.transpose(1, 2).reshape(flat.size(0), -1)
    out = out[:, :resampled_length(shape[-1], orig, new)]
    return out.reshape(*shape[:-1], out.size(-1))


def prepare(wave: Tensor, sample_rate: int, device: torch.device | str | None = None) -> Tensor:
    """[C, N] or [N] audio at sample_rate -> mono [N24] at 24 kHz with a peak of 0.9 (scaled before resampling)."""
    if wave.ndim == 1:
        wave = wave[None]
    if wave.ndim != 2:
        raise ValueError("expected audio of shape [channels, samples] or [samples]")
    wave = wave.to(device=device, dtype=torch.float32).mean(0)
    peak = wave.abs().max()
    wave = torch.where(peak > 0, wave / peak * PEAK, wave)
    return resample(wave, int(sample_rate), SR)


def scale_peak(wave: Tensor) -> Tensor:
    """[..., N] -> each row scaled to a peak of 0.9 (a silent row is left as it is)."""
    peak = wave.abs().amax(-1, keepdim=True)
    return torch.where(peak > 0, wave / peak * PEAK, wave)


def _fbank_tables(device: torch.device) -> tuple[Tensor, Tensor]:
    """The povey window [400] and Kaldi's mel filters [80, 257] (20 Hz to 8 kHz, 512-point spectrum at 16 kHz)."""
    window = torch.hann_window(400, periodic=False).pow(0.85)
    bins, padded, low, high = 80, 512, 20.0, 8000.0
    mel_low = 1127.0 * math.log(1.0 + low / 700.0)
    mel_high = 1127.0 * math.log(1.0 + high / 700.0)
    delta = (mel_high - mel_low) / (bins + 1)
    index = torch.arange(bins).unsqueeze(1)
    left = mel_low + index * delta
    center = mel_low + (index + 1.0) * delta
    right = mel_low + (index + 2.0) * delta
    mel = (1127.0 * (1.0 + (FEATURE_RATE / padded) * torch.arange(padded // 2) / 700.0).log()).unsqueeze(0)
    up = (mel - left) / (center - left)
    down = (right - mel) / (right - center)
    filters = torch.max(torch.zeros(1), torch.min(up, down))
    return window.to(device), F.pad(filters, (0, 1)).to(device)


def kaldi_fbank(waves: Tensor) -> Tensor:
    """[k, n] 16 kHz waveforms -> [k, frames, 80] log mel energies (snip_edges framing)."""
    size, shift, padded = 400, 160, 512
    window, mel = _cached(("fbank", waves.device), lambda: _fbank_tables(waves.device))
    frames = waves.unfold(-1, size, shift)
    frames = frames - frames.mean(-1, keepdim=True)
    frames = frames - 0.97 * torch.cat((frames[..., :1], frames[..., :-1]), -1)
    power = torch.fft.rfft(F.pad(frames * window, (0, padded - size))).abs().pow(2)
    return torch.matmul(power, mel.T).clamp_min(torch.finfo(torch.float).eps).log()


def frames_of(samples: int) -> int:
    """Latent frames (20 ms) of a 24 kHz waveform of `samples` samples."""
    n16 = resampled_length(samples, SR, FEATURE_RATE)
    n16 += 320 + max(0, 320 - n16)
    return (1 + (n16 - 400) // 160) // 2


@torch.no_grad()
def input_features(waves: Tensor) -> Tensor:
    """Equal-length prepared waveforms [k, N] at 24 kHz -> the model's input features [k, frames_of(N), 160]."""
    wave = resample(waves.float(), SR, FEATURE_RATE, double=True)
    wave = F.pad(wave, (160, 160 + max(0, 320 - wave.size(-1))))
    fbank = kaldi_fbank(wave)
    fbank = (fbank - fbank.mean(1, keepdim=True)) / torch.sqrt(fbank.var(1, keepdim=True) + 1e-5)
    pairs = fbank.size(1) // 2
    return fbank[:, :pairs * 2].reshape(fbank.size(0), pairs, -1)
