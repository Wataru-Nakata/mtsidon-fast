"""Where the conditioner's time goes: each part of the w2v-BERT layers timed on its own (with a device
synchronization around it), with the arithmetic it does, and the CUDA kernels of one pass by name.

    python tools/profile_conditioner.py --out outputs/profile [--shapes 4x6000,8x1500,2x1500,1x150] [--compiled]

--compiled: the layers compiled, as the fast configuration runs them (the parts are then not timed one by one: the
kernels by name show what the compiler fused).
"""

import argparse
import collections
import json
import os
import time
from pathlib import Path

import torch

PARTS = ("ffn1_layer_norm", "ffn1", "self_attn_layer_norm", "self_attn", "conv_module", "ffn2_layer_norm", "ffn2",
         "final_layer_norm")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.environ.get("MTSIDON_FAST_MODEL", "sarulab-speech/MT-Sidon"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shapes", default="4x6000,8x1500,2x1500,1x150")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--peak", type=float, default=989e12)
    parser.add_argument("--compiled", action="store_true")
    args = parser.parse_args()
    from mtsidon_fast import MTSidon

    m = MTSidon.from_pretrained(args.model, dtype=args.dtype, graphs=False, compile=args.compiled)
    conditioner = m.conditioner
    layers = conditioner.model.encoder.layers
    seconds = collections.Counter()

    def scoped(module, name):
        forward = module.forward

        def wrapped(*a, **k):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = forward(*a, **k)
            torch.cuda.synchronize()
            seconds[name] += time.perf_counter() - t0
            return out

        module.forward = wrapped

    for layer in [] if args.compiled else layers:
        for name in PARTS:
            scoped(getattr(layer, name), name)
        scoped(layer, "layer")
    width = conditioner.work[2]
    inner = layers[0].ffn1.intermediate_dense.out_features
    report = {"gpu": torch.cuda.get_device_name(), "dtype": args.dtype, "shapes": {}}
    for shape in args.shapes.split(","):
        rows, frames = (int(v) for v in shape.split("x"))
        features = torch.randn(rows, frames, conditioner.width, device="cuda")
        activity = torch.rand(rows, frames, device="cuda")
        run = lambda: conditioner._forward(features, activity, 1 - activity, None)  # noqa: E731
        with torch.no_grad():
            for _ in range(3):
                run()
            seconds.clear()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            run()
            torch.cuda.synchronize()
            whole = time.perf_counter() - t0
            parts = dict(seconds)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA,
                                                    torch.profiler.ProfilerActivity.CPU]) as prof:
                run()
                torch.cuda.synchronize()
        cells = rows * frames * len(layers)
        work = {"ffn1": 2 * 2 * width * inner * cells, "ffn2": 2 * 2 * width * inner * cells,
                "self_attn": 2 * (4 * width * width + 2 * frames * width + conditioner.work[3] * width) * cells,
                "conv_module": 2 * (2 * width * width + width * width + 31 * width) * cells}
        entry = {"whole_ms": whole * 1e3, "layers_ms": parts.get("layer", 0) * 1e3, "parts": {}}
        for name in () if args.compiled else PARTS:
            entry["parts"][name] = {"ms": parts.get(name, 0) * 1e3}
            if name in work:
                entry["parts"][name]["tflops"] = work[name] / parts[name] / 1e12
                entry["parts"][name]["share_of_peak"] = work[name] / parts[name] / args.peak
        if not args.compiled:
            entry["parts"]["rest of the layers"] = {
                "ms": (parts.get("layer", 0) - sum(parts.get(n, 0) for n in PARTS)) * 1e3}
            entry["parts"]["outside the layers"] = {"ms": (whole - parts.get("layer", 0)) * 1e3}
        events = [e for e in prof.key_averages() if e.device_type.name == "CUDA"]
        total = sum(e.self_device_time_total for e in events) or 1
        entry["kernels_ms"] = total / 1e3
        entry["kernels"] = [{"ms": e.self_device_time_total / 1e3, "count": e.count, "name": e.key[:120]}
                            for e in sorted(events, key=lambda e: -e.self_device_time_total)[:25]]
        report["shapes"][shape] = entry
        print(f"== {shape}: {whole * 1e3:.1f} ms (with a synchronization around every part); kernels "
              f"{total / 1e3:.1f} ms")
        for name, part in entry["parts"].items():
            extra = f"  {part['tflops']:6.0f} TFLOPS {100 * part['share_of_peak']:5.1f} %" if "tflops" in part else ""
            print(f"  {part['ms']:8.2f} ms  {name}{extra}")
        for kernel in entry["kernels"][:25 if args.compiled else 18]:
            print(f"    {kernel['ms']:8.2f} ms {kernel['count']:5d}x  {kernel['name']}")
    args.out.mkdir(parents=True, exist_ok=True)
    name = "profile_conditioner_compiled.json" if args.compiled else "profile_conditioner.json"
    (args.out / name).write_text(json.dumps(report, indent=1))
    print("PROFILE DONE")


if __name__ == "__main__":
    main()
