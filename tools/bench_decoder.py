"""Time the waveform decoder's backends on the shapes the pipeline decodes, and profile the TensorRT engine per layer.

    python tools/bench_decoder.py --out <dir>

Writes <out>/decoder.json: seconds per call (best of several, synchronized) for every (backend, rows, frames), the
SNR of each backend against float32 PyTorch on a real latent when --refs has one, and the engine's layer times.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import torch

SHAPES = ((1, 150), (1, 500), (1, 782), (2, 766), (4, 766), (8, 782))


def timed(fn, repeat: int = 8) -> float:
    fn()
    best = float("inf")
    for _ in range(repeat):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.environ.get("MTSIDON_FAST_MODEL", "sarulab-speech/MT-Sidon"))
    parser.add_argument("--refs", type=Path, default=os.environ.get("MTSIDON_FAST_REFS"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from mtsidon_fast.checkpoint import cache_dir, digest, read_config, read_state, resolve
    from mtsidon_fast.decoder import WaveDecoder
    from mtsidon_fast.modules import Decoder, fold_weight_norm

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    directory = resolve(args.model)
    vae = read_config(directory)["vae"]
    state = fold_weight_norm(read_state(directory, "vae.decoder."))
    module = Decoder(int(vae["latent_dim"]), int(vae["decoder_channels"]), vae.get("decoder_rates", (8, 5, 4, 3)))
    module.load_state_dict(state)
    module = module.cuda().eval().requires_grad_(False)
    mean, var = (read_state(directory, f"vae.{n}")[""].cuda() for n in ("mean", "var"))
    tag = f"decoder-{digest(state)}"
    report = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "seconds": {}, "snr": {}}

    backends = {}
    backends["torch float32"] = lambda z: module(z).float()
    half = copy.deepcopy(module).half()
    backends["torch float16"] = lambda z: half(z.half()).float()
    engines = {name: WaveDecoder(module, backend="trt", dtype=dtype, fold=fold, cache=cache_dir(), tag=tag)
               for name, dtype, fold in (("float16", "float16", False), ("float16 folded", "float16", True),
                                         ("float32 folded", "float32", True))}
    for name, wd in engines.items():
        backends[f"tensorrt {name}"] = wd._decode
    fused = WaveDecoder(module, backend="fused", dtype="float16")
    fused32 = WaveDecoder(module, backend="fused", dtype="float32")

    def with_benchmark(fn, flag):
        def run(z):
            torch.backends.cudnn.benchmark = flag
            try:
                return fn(z)
            finally:
                torch.backends.cudnn.benchmark = False
        return run

    backends["fused float16"] = with_benchmark(fused._decode, False)
    backends["fused float16, cudnn benchmark"] = with_benchmark(fused._decode, True)
    backends["fused float32"] = with_benchmark(fused32._decode, False)
    # the first call at a shape not seen before (cuDNN's algorithm choice, allocations)
    with torch.no_grad():
        for name in ("fused float16", "fused float16, cudnn benchmark", "tensorrt float16 folded"):
            z = torch.randn(1, module.model[0].in_channels, 333 if "benchmark" in name else 334, device="cuda")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            backends[name](z)
            torch.cuda.synchronize()
            report.setdefault("first_call_seconds", {})[name] = time.perf_counter() - t0
    print("first call at a new shape (s):", json.dumps(report["first_call_seconds"]))
    # a real latent, for the precision of each backend against float32 PyTorch
    real = None
    if args.refs and (Path(args.refs) / "ami30.pt").exists():
        d = torch.load(Path(args.refs) / "ami30.pt")
        real = (d["latent"].cuda() * torch.sqrt(var + 1e-5) + mean)[:, :766].transpose(1, 2).contiguous()
        with torch.no_grad():
            ref = backends["torch float32"](real)
            for name, fn in backends.items():
                out = fn(real).reshape(ref.shape)
                noise = (out.double() - ref.double()).square().sum()
                report["snr"][name] = float(10 * torch.log10(ref.double().square().sum() / noise)) if noise > 0 else None
                report.setdefault("peak", {})[name] = float(out.abs().max())
        print("SNR against torch float32 (dB):", json.dumps(report["snr"]))
    with torch.no_grad():
        for rows, frames in SHAPES:
            z = torch.randn(rows, module.model[0].in_channels, frames, device="cuda") if real is None else \
                real[:1, :, :1].expand(rows, -1, frames).contiguous() * 0 + real.repeat(4, 1, 2)[:rows, :, :frames]
            for name, fn in backends.items():
                seconds = timed(lambda: fn(z))
                report["seconds"].setdefault(name, {})[f"{rows}x{frames}"] = seconds
            print(f"{rows}x{frames}: " + "  ".join(f"{n} {s[f'{rows}x{frames}'] * 1e3:.2f} ms"
                                                  for n, s in report["seconds"].items()))
    # per-layer times of the engines at 4 x 766, in the order they run
    import tensorrt as trt

    class Profiler(trt.IProfiler):
        def __init__(self):
            super().__init__()
            self.times = {}

        def report_layer_time(self, name, ms):
            self.times[name] = self.times.get(name, 0.0) + ms

    z = torch.randn(4, module.model[0].in_channels, 766, device="cuda")
    for engine_name in ("float16", "float16 folded"):
        wd = engines[engine_name]
        ctx = wd.engine.context()
        profiler = Profiler()
        wd._decode(z)
        ctx.profiler = profiler
        runs = 5
        for _ in range(runs):
            wd._decode(z)
            torch.cuda.synchronize()
        layers = [(ms / runs, name) for name, ms in profiler.times.items()]
        total = sum(ms for ms, _ in layers)
        kinds = {}
        for ms, name in layers:
            low = name.lower()
            kind = "convolution" if "conv" in low else "pointwise" if any(
                w in low for w in ("sin", "mul", "add", "pow", "recip", "div", "pwn", "alpha", "tanh")) else "other"
            kinds[kind] = kinds.get(kind, 0.0) + ms
        report.setdefault("layers", {})[engine_name] = {"total_ms": total, "kinds_ms": kinds,
                                                        "in_order": [(round(ms, 3), name[:200]) for ms, name in layers]}
        print(f"engine {engine_name!r} at 4x766: {total:.2f} ms in {len(layers)} layers; by kind {json.dumps(kinds)}")
        for ms, name in layers[-28:]:
            print(f"  {ms:7.3f} ms  {name[:150]}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "decoder.json").write_text(json.dumps(report, indent=1))
    print("DECODER BENCH DONE")


if __name__ == "__main__":
    main()
