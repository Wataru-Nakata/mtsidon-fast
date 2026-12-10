"""The model's own modules: speaker kernels, readout head, the SSL-VAE's bottleneck and waveform decoder.

Parameter names follow MT-Sidon's release (https://github.com/sarulab-speech/Sidon, MIT licence), so its
state dict loads as it is; the decoder (the DAC decoder of descript-audio-codec, MIT licence) is rebuilt with
plain convolutions, the weight normalization folded into the weights at load time.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class SpeakerKernels(nn.Module):
    """x + K_spk(x * a), then x + K_bg(x * b) on the updated x: the target speaker's activity a and the other
    speakers' activity b injected at the input of encoder layer 1 (NeMo's speaker-kernel injection)."""

    def __init__(self, width: int):
        super().__init__()
        self.target = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Identity(), nn.Linear(width, width))
        self.background = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Identity(), nn.Linear(width, width))

    def forward(self, x: Tensor, target: Tensor, background: Tensor) -> Tensor:
        """x [R, T, H]; target and background [R, T] in [0, 1]."""
        x = x + self.target(x * target[:, :, None].to(x.dtype))
        return x + self.background(x * background[:, :, None].to(x.dtype))


class ReadoutHead(nn.Module):
    """Encoder output [R, T, C] -> standardized latents [R, T, D]."""

    def __init__(self, width: int, hidden: int, latent: int):
        super().__init__()
        self.projection = nn.Linear(width, hidden)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, latent))

    def forward(self, condition: Tensor) -> Tensor:
        return self.head(self.projection(condition))


class Bottleneck(nn.Module):
    """The SSL-VAE's posterior: features [.., C] -> mean and log-variance [.., D]."""

    def __init__(self, width: int, hidden: int, latent: int):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, 2 * latent))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        mu, logvar = self.encoder(x).chunk(2, dim=-1)
        return mu, logvar


class Snake(nn.Module):
    """x + sin(alpha x)^2 / alpha, per channel. wide: computed in float32 whatever the input's precision (the
    argument of the sine loses most of its bits in half precision), with the result cast back."""

    wide = False

    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: Tensor) -> Tensor:
        if self.wide and x.dtype != torch.float32:
            y = x.float()
            return (y + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * y).pow(2)).to(x.dtype)
        return x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).pow(2)


class ResidualUnit(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.block = nn.Sequential(
            Snake(channels), nn.Conv1d(channels, channels, 7, dilation=dilation, padding=3 * dilation),
            Snake(channels), nn.Conv1d(channels, channels, 1))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.block(x)


class DecoderBlock(nn.Module):
    def __init__(self, inputs: int, outputs: int, stride: int):
        super().__init__()
        self.block = nn.Sequential(
            Snake(inputs), nn.ConvTranspose1d(inputs, outputs, 2 * stride, stride=stride,
                                              padding=math.ceil(stride / 2)),
            ResidualUnit(outputs, 1), ResidualUnit(outputs, 3), ResidualUnit(outputs, 9))

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class Decoder(nn.Module):
    """Raw latents [B, D, T] -> waveforms [B, 1, samples_of(T)] in [-1, 1] at 24 kHz.

    With rates (8, 5, 4, 3) a frame becomes 480 samples and T frames 480 T - 13 samples (the odd strides lose a
    sample each time they are applied). `receptive` is the number of latent frames on each side that an output
    sample can depend on, with a margin: decoding a piece with that much context gives the samples of the whole
    decode."""

    receptive = 12

    def __init__(self, latent: int, channels: int, rates=(8, 5, 4, 3)):
        super().__init__()
        self.rates = tuple(int(r) for r in rates)
        layers: list[nn.Module] = [nn.Conv1d(latent, channels, 7, padding=3)]
        for i, stride in enumerate(self.rates):
            layers.append(DecoderBlock(channels // 2**i, channels // 2 ** (i + 1), stride))
        layers += [Snake(channels // 2 ** len(self.rates)), nn.Conv1d(channels // 2 ** len(self.rates), 1, 7, padding=3),
                   nn.Tanh()]
        self.model = nn.Sequential(*layers)

    def samples_of(self, frames: int) -> int:
        n = frames
        for stride in self.rates:
            n = n * stride + stride - 2 * math.ceil(stride / 2)
        return n

    def forward(self, z: Tensor) -> Tensor:
        return self.model(z)


def fold_weight_norm(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """A state dict with weight-normalized convolutions (weight_g / weight_v, or the parametrization's
    original0 / original1) -> the same with plain `weight` tensors: g v / |v|, the norm over all but dim 0."""
    out = {}
    pairs = (("weight_g", "weight_v"), ("parametrizations.weight.original0", "parametrizations.weight.original1"))
    for key, value in state.items():
        for g_name, v_name in pairs:
            if key.endswith(g_name):
                v = state[key[:-len(g_name)] + v_name].double()
                norm = v.flatten(1).norm(dim=1).reshape(-1, *([1] * (v.dim() - 1)))
                out[key[:-len(g_name)] + "weight"] = (value.double() * v / norm).float()
                break
            if key.endswith(v_name):
                break
        else:
            out[key] = value
    return out


def with_precision(decoder: Decoder, dtype: torch.dtype, wide_snake: bool = False) -> Decoder:
    """A copy of the decoder with its convolutions in `dtype`; wide_snake keeps the Snake activations in float32."""
    import copy

    decoder = copy.deepcopy(decoder)
    for module in decoder.modules():
        if isinstance(module, Snake):
            module.wide = wide_snake
            module.to(torch.float32 if wide_snake else dtype)
        elif isinstance(module, (nn.Conv1d, nn.ConvTranspose1d)):
            module.to(dtype)
    return decoder
