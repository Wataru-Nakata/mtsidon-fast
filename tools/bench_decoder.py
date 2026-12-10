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
    torch.backends.cudnn.benchmark = True
    engines = {name: WaveDecoder(module, backend="trt", dtype=dtype, snake_float32=wide, cache=cache_dir(), tag=tag)
               for name, dtype, wide in (("float16", "float16", False), ("float16, snake float32", "float16", True),
                                         ("float32", "float32", False))}  # TensorRT has no bfloat16 deconvolution
    for name, wd in engines.items():
        backends[f"tensorrt {name}"] = wd._decode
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
    # per-layer times of the float16 engine at 4 x 766
    import tensorrt as trt

    class Profiler(trt.IProfiler):
        def __init__(self):
            super().__init__()
            self.times = {}

        def report_layer_time(self, name, ms):
            self.times[name] = self.times.get(name, 0.0) + ms

    wd = engines["float16"]
    ctx = wd.engine.context()
    profiler = Profiler()
    z = torch.randn(4, module.model[0].in_channels, 766, device="cuda")
    wd._decode(z)
    ctx.profiler = profiler
    runs = 5
    for _ in range(runs):
        wd._decode(z)
        torch.cuda.synchronize()
    layers = sorted(((ms / runs, name) for name, ms in profiler.times.items()), reverse=True)
    total = sum(ms for ms, _ in layers)
    report["layers_ms_4x766"] = [(round(ms, 3), name[:160]) for ms, name in layers[:40]]
    report["layers_total_ms"] = total
    kinds = {}
    for ms, name in layers:
        low = name.lower()
        kind = "deconvolution" if "convtranspose" in low or "deconv" in low else "convolution" if "conv" in low else \
            "pointwise" if any(w in low for w in ("sin", "mul", "add", "pow", "recip", "div", "pwn")) else "other"
        kinds[kind] = kinds.get(kind, 0.0) + ms
    report["layer_kinds_ms"] = kinds
    print(f"engine layers at 4x766: {total:.2f} ms in {len(layers)} layers; by kind {json.dumps(kinds)}")
    for ms, name in layers[:25]:
        print(f"  {ms:7.3f} ms  {name[:150]}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "decoder.json").write_text(json.dumps(report, indent=1))
    print("DECODER BENCH DONE")


if __name__ == "__main__":
    main()
