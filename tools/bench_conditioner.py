"""Time the conditioner pass (feature projection, speaker kernels, 24 encoder layers, readout) by shape.

    python tools/bench_conditioner.py --out <dir> [--dtype float16]

For every (rows, frames) it reports the seconds of one call (best of several, synchronized) with the CUDA graph
replayed and with the same compiled layers run eagerly. The time of the smallest shape is the pass's floor: what
is left when there is almost nothing to compute, that is the cost of launching its kernels. Writes
<out>/conditioner_<dtype>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

SHAPES = [(r, t) for t in (25, 50, 150, 500, 1500) for r in (1, 2, 4, 8)] + [(r, t) for t in (3000, 6000)
                                                                           for r in (1, 2, 4)]


def timed(fn, repeat: int = 10) -> float:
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
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dtype", default="float16")
    args = parser.parse_args()

    from mtsidon_fast import MTSidon

    m = MTSidon.from_pretrained(args.model, diarizer=None, dtype=args.dtype, decoder_backend="torch")
    conditioner = m.conditioner
    report = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "dtype": args.dtype, "replay": {},
              "eager": {}}
    generator = torch.Generator(device="cuda").manual_seed(0)
    for rows, frames in SHAPES:
        features = torch.randn(rows, frames, conditioner.width, device="cuda", generator=generator)
        target = (torch.rand(rows, frames, device="cuda", generator=generator) > 0.5).float()
        background = (torch.rand(rows, frames, device="cuda", generator=generator) > 0.5).float()
        key = f"{rows}x{frames}"
        conditioner.graphs = True
        report["replay"][key] = timed(lambda: conditioner(features, target, background, copy=False))
        conditioner.graphs = False
        report["eager"][key] = timed(lambda: conditioner(features, target, background))
        seconds = rows * frames / 50
        print(f"{key:8s} replay {report['replay'][key] * 1e3:8.2f} ms  eager {report['eager'][key] * 1e3:8.2f} ms  "
              f"replay per second of audio and row {report['replay'][key] * 1e6 / seconds:7.1f} us", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"conditioner_{args.dtype}.json").write_text(json.dumps(report, indent=1))
    print("CONDITIONER BENCH DONE")


if __name__ == "__main__":
    main()
