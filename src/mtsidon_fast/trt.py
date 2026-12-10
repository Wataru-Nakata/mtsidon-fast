"""TensorRT helpers shared by the engines of this package: build from an ONNX file, cache, and run on torch tensors.

One TensorRT logger and runtime serve the process (TensorRT keeps the first logger it is given), shared with
nemotron_diar_trt, whose diarizer engines run in the same process.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import torch

log = logging.getLogger("mtsidon_fast")


def _trt():
    import tensorrt as trt

    return trt


def logger():
    from nemotron_diar_trt.trt import trt_logger

    return trt_logger(_trt())


def runtime():
    from nemotron_diar_trt import trt as shared

    if shared._RUNTIME is None:
        shared._RUNTIME = _trt().Runtime(logger())
    return shared._RUNTIME


def engine_tag(version: int, options) -> str:
    """The cache key of an engine: export version, GPU, TensorRT version and the build options."""
    trt = _trt()
    major, minor = torch.cuda.get_device_capability()
    gpu = torch.cuda.get_device_name().replace(" ", "_").replace("/", "_")
    digest = hashlib.sha1(json.dumps(asdict(options), sort_keys=True).encode()).hexdigest()[:8]
    return f"v{version}-{gpu}-sm{major}{minor}-trt{trt.__version__}-{digest}"


def build(onnx_path: Path, engine_path: Path, profiles: list[dict], opt_level: int = 3,
          workspace_gb: float = 16.0) -> float:
    """Build a strongly typed engine. profiles: one {input name: (min, opt, max) shapes} per optimization
    profile. Returns the build time in seconds."""
    trt = _trt()
    builder = trt.Builder(logger())
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger())
    if not parser.parse_from_file(str(onnx_path)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"failed to parse {onnx_path}:\n{errors}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    config.builder_optimization_level = opt_level
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.clear_flag(trt.BuilderFlag.TF32)
    for shapes in profiles:
        profile = builder.create_optimization_profile()
        for name, (low, opt, high) in shapes.items():
            profile.set_shape(name, low, opt, high)
        config.add_optimization_profile(profile)
    t0 = time.time()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT failed to build {engine_path}")
    engine_path.write_bytes(serialized)
    return time.time() - t0


def ensure(directory: Path, options, export, profiles: list[dict], opt_level: int = 3, rebuild: bool = False,
           name: str = "model") -> Path:
    """The engine in `directory` for these options, built if missing: export(onnx path) writes the ONNX file.
    build.json is written last and marks a complete build."""
    meta = directory / "build.json"
    engine = directory / f"{name}.engine"
    if not rebuild and meta.exists() and json.loads(meta.read_text()).get("options") == asdict(options):
        return engine
    directory.mkdir(parents=True, exist_ok=True)
    meta.unlink(missing_ok=True)
    log.warning("building the TensorRT engine in %s (once per GPU / TensorRT / options)", directory)
    t0 = time.time()
    onnx_path = directory / "onnx" / f"{name}.onnx"
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    export(onnx_path)
    export_seconds = time.time() - t0
    build_seconds = build(onnx_path, engine, profiles, opt_level)
    shutil.rmtree(directory / "onnx")
    meta.write_text(json.dumps({"options": asdict(options), "export_seconds": export_seconds,
                                "build_seconds": build_seconds, "torch": torch.__version__}, indent=1))
    return engine


class Engine:
    """A deserialized engine with one execution context per optimization profile, all on one scratch buffer
    (they run one at a time, on the caller's stream)."""

    def __init__(self, path: Path):
        trt = _trt()
        self.trt = trt
        self.engine = runtime().deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"failed to deserialize {path}; rebuild it")
        self.scratch = torch.empty(max(self.engine.device_memory_size_v2, 1), dtype=torch.uint8, device="cuda")
        self.contexts: dict[int, object] = {}

    def context(self, profile: int = 0):
        ctx = self.contexts.get(profile)
        if ctx is None:
            ctx = self.engine.create_execution_context(self.trt.ExecutionContextAllocationStrategy.USER_MANAGED)
            ctx.set_device_memory(self.scratch.data_ptr(), self.scratch.numel())
            if profile:
                ctx.set_optimization_profile_async(profile, torch.cuda.current_stream().cuda_stream)
            self.contexts[profile] = ctx
        return ctx

    def run(self, inputs: dict[str, torch.Tensor], outputs: dict[str, torch.Tensor], profile: int = 0) -> None:
        """Execute on the current stream: `inputs` set the shapes, `outputs` are preallocated."""
        ctx = self.context(profile)
        for name, tensor in inputs.items():
            if tuple(ctx.get_tensor_shape(name)) != tuple(tensor.shape):
                ctx.set_input_shape(name, tuple(tensor.shape))
            ctx.set_tensor_address(name, tensor.data_ptr())
        for name, tensor in outputs.items():
            ctx.set_tensor_address(name, tensor.data_ptr())
        if not ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execution failed")
