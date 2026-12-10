"""The floating-point operations of the model's arithmetic, for utilization figures.

Counted: two per multiply-add of the linear layers, the convolutions and the attention products, on the frames of
the input. Not counted: padding, the context of decoded pieces, activations, normalizations, the diarizer.
"""

from __future__ import annotations

from torch import nn

H200_FP16_DENSE = 989e12  # NVIDIA H200 (SXM), FP16 Tensor Core without sparsity, operations per second


def weights_per_frame(*modules: nn.Module, skip: tuple[str, ...] = ("distance_embedding",)) -> int:
    """Multiply-adds per frame of layers applied once per frame: the elements of every linear and convolution
    weight (out x in / groups x kernel)."""
    total = 0
    for module in modules:
        for name, parameter in module.named_parameters():
            if parameter.dim() >= 2 and not any(s in name for s in skip):
                total += parameter.numel()
    return total


def conditioner_flops(per_frame: int, layers: int, width: int, distances: int, rows: int, frames: int) -> int:
    """per_frame: weights_per_frame of the encoder, the speaker kernels and the readout. Each layer's attention
    adds, per query, width multiply-adds per key for the scores and as many for the values, and width per
    relative distance for the position scores."""
    attention = layers * (2 * frames * width + distances * width)
    return 2 * rows * frames * (per_frame + attention)


def decoder_per_frame(decoder: nn.Module) -> int:
    """Multiply-adds per latent frame of the waveform decoder: every convolution at the rate it runs at."""
    total, rate = 0, 1
    for module in decoder.modules():
        if isinstance(module, nn.ConvTranspose1d):
            total += module.weight.numel() * rate  # per output sample: in x out x kernel / stride
            rate *= module.stride[0]
        elif isinstance(module, nn.Conv1d):
            total += module.weight.numel() * rate
    return total
