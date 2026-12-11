"""One convolution as a TensorRT engine that reads and writes channels-last half-precision tensors in place.

TensorRT's half-precision convolutions are about twice as fast as cuDNN's at the decoder's narrow, high-rate
layers. Its elementwise layers are the opposite (a Snake is several passes), so the decoder takes only the
convolutions from TensorRT: each is an engine of one layer whose input and output are declared in TensorRT's
channels-last format, which for a multiple of eight channels is the memory of a PyTorch channels-last tensor,
so that nothing is copied on either side.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from . import trt as helpers

VERSION = 1  # of the engines built here: raise it when `build` changes


def build(conv: nn.Module, rows: tuple[int, int, int], length: tuple[int, int, int], opt_level: int = 3,
          layout: str = "HWC8") -> bytes:
    """A serialized engine for conv, a Conv2d or ConvTranspose2d on [B, C, 1, T] with groups 1 and channel counts
    that are multiples of 8. rows, length: (min, opt, max) of B and T."""
    trt = helpers._trt()
    builder = trt.Builder(helpers.logger())
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    x = network.add_input("x", trt.float16, (-1, conv.in_channels, 1, -1))
    weight = np.ascontiguousarray(conv.weight.detach().cpu().numpy().astype(np.float16))
    bias = np.ascontiguousarray(conv.bias.detach().cpu().numpy().astype(np.float16))
    if isinstance(conv, nn.ConvTranspose2d):
        layer = network.add_deconvolution_nd(x, conv.out_channels, conv.kernel_size, trt.Weights(weight),
                                             trt.Weights(bias))
        layer.pre_padding = conv.padding
        layer.post_padding = tuple(p - o for p, o in zip(conv.padding, conv.output_padding))
    else:
        layer = network.add_convolution_nd(x, conv.out_channels, conv.kernel_size, trt.Weights(weight),
                                           trt.Weights(bias))
        layer.padding_nd = conv.padding
        layer.dilation_nd = conv.dilation
    layer.stride_nd = conv.stride
    y = layer.get_output(0)
    y.name = "y"
    network.mark_output(y)
    for tensor in (x, y):
        tensor.allowed_formats = 1 << int(getattr(trt.TensorFormat, layout))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 16 << 30)
    config.builder_optimization_level = opt_level
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.clear_flag(trt.BuilderFlag.TF32)
    profile = builder.create_optimization_profile()
    profile.set_shape("x", *((b, conv.in_channels, 1, t) for b, t in zip(rows, length)))
    config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT failed to build a convolution engine")
    return bytes(serialized)


class TrtConv(nn.Module):
    """conv (a Conv2d or ConvTranspose2d on [B, C, 1, T], half precision, channels last) run by TensorRT. Shapes
    outside rows x length (each (min, opt, max)) are run by `fallback`, conv itself unless given."""

    def __init__(self, conv: nn.Module, rows: tuple[int, int, int], length: tuple[int, int, int],
                 fallback: nn.Module | None = None, cache: Path | None = None, name: str = "conv",
                 opt_level: int = 3):
        super().__init__()
        if conv.in_channels % 8 or conv.out_channels % 8 or conv.groups != 1:
            raise ValueError("channel counts must be multiples of 8, in one group")
        self.fallback = conv if fallback is None else fallback
        self.in_channels, self.out_channels = conv.in_channels, conv.out_channels
        self.transposed = isinstance(conv, nn.ConvTranspose2d)
        self.kernel, self.stride, self.padding = conv.kernel_size[1], conv.stride[1], conv.padding[1]
        self.dilation = conv.dilation[1]
        self.extra = conv.output_padding[1] if self.transposed else 0
        self.rows, self.length = rows, length
        trt = helpers._trt()
        path = None
        if cache is not None:  # an engine is for one GPU model, TensorRT version, set of weights and shape range
            key = hashlib.sha1()
            for part in (conv.weight, conv.bias):
                key.update(part.detach().float().cpu().numpy().tobytes())
            key.update(repr((type(conv).__name__, conv.stride, conv.padding, conv.dilation, rows, length,
                             torch.cuda.get_device_name(), trt.__version__, VERSION, opt_level)).encode())
            path = Path(cache) / f"{name}-{key.hexdigest()[:16]}.engine"
        self.engine = None
        if path is not None and path.exists():
            self.engine = helpers.runtime().deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            serialized = build(conv, rows, length, opt_level)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                scratch = path.with_suffix(f".{id(self)}.tmp")
                scratch.write_bytes(serialized)
                scratch.replace(path)
            self.engine = helpers.runtime().deserialize_cuda_engine(serialized)
        if self.engine is None:
            raise RuntimeError("failed to deserialize a convolution engine")
        self.scratch = torch.empty(max(self.engine.device_memory_size_v2, 1), dtype=torch.uint8, device="cuda")
        self.context = self.engine.create_execution_context(trt.ExecutionContextAllocationStrategy.USER_MANAGED)
        self.context.set_device_memory(self.scratch.data_ptr(), self.scratch.numel())
        self._shape = None
        self.fallbacks = 0  # calls outside the profile, passed to the fallback module

    def out_length(self, length: int) -> int:
        if self.transposed:
            return (length - 1) * self.stride - 2 * self.padding + self.kernel + self.extra
        return (length + 2 * self.padding - self.dilation * (self.kernel - 1) - 1) // self.stride + 1

    def information(self) -> str:
        trt = helpers._trt()
        return self.engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)

    def forward(self, x: Tensor) -> Tensor:
        batch, _, _, length = x.shape
        if (not self.rows[0] <= batch <= self.rows[2] or not self.length[0] <= length <= self.length[2]
                or x.dtype != torch.float16):
            self.fallbacks += 1
            return self.fallback(x)
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        y = torch.empty((batch, self.out_channels, 1, self.out_length(length)), dtype=x.dtype, device=x.device,
                        memory_format=torch.channels_last)
        if self._shape != (batch, length):
            self.context.set_input_shape("x", (batch, self.in_channels, 1, length))
            self._shape = (batch, length)
        self.context.set_tensor_address("x", x.data_ptr())
        self.context.set_tensor_address("y", y.data_ptr())
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return y
