"""What the GPU's matrix products reach in half precision, as a ceiling for the utilization figures: one large
square product, and products shaped like the model's layers (rows x width times width x width).

    python tools/bench_matmul.py --out outputs/matmul
"""

import argparse
import json
import time
from pathlib import Path

import torch

SHAPES = {  # name: (rows, inner, columns)
    "square 8192": (8192, 8192, 8192),
    "conditioner ffn in, 4 x 6000 frames": (24000, 1024, 4096),
    "conditioner ffn out, 4 x 6000 frames": (24000, 4096, 1024),
    "conditioner ffn in, 1 x 150 frames": (150, 1024, 4096),
    "decoder 768 channels, 4 x 15 s": (4 * 750 * 8, 768, 768),
    "decoder 384 channels, 4 x 15 s": (4 * 750 * 40, 384, 384),
    "decoder 192 channels, 4 x 15 s": (4 * 750 * 160, 192, 192),
    "decoder 96 channels, 4 x 15 s": (4 * 750 * 480, 96, 96),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "shapes": {}}
    for name, (rows, inner, columns) in SHAPES.items():
        entry = {}
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            a = torch.randn(rows, inner, device="cuda", dtype=dtype)
            b = torch.randn(inner, columns, device="cuda", dtype=dtype)
            out = torch.empty(rows, columns, device="cuda", dtype=dtype)
            for _ in range(3):
                torch.matmul(a, b, out=out)
            best = float("inf")
            for _ in range(10):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                torch.matmul(a, b, out=out)
                torch.cuda.synchronize()
                best = min(best, time.perf_counter() - t0)
            entry[str(dtype).split(".")[-1]] = {"ms": best * 1e3, "tflops": 2 * rows * inner * columns / best / 1e12}
            del a, b, out
        report["shapes"][name] = entry
        print(name, json.dumps({k: f"{v['tflops']:.0f} TFLOPS in {v['ms']:.3f} ms" for k, v in entry.items()}), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "matmul.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
