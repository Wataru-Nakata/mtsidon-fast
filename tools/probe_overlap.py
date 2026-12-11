"""Can the conditioner and the decoder share the GPU? Both alone, both at once on two streams (independent
inputs), and a call's work as a pipeline: the conditioner pass of the next rows on one stream while the rows
before them are decoded on another.

    python tools/probe_overlap.py --refs <dumps> --out <dir> [--cases ami120,ami30_k6,ami60]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch


def sample(fn, n: int = 7) -> dict:
    times = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return {"median": statistics.median(times), "best": min(times)}


def snr(x, ref) -> float:
    x, ref = x.float(), ref.float()
    return float(10 * torch.log10(ref.pow(2).sum() / (x - ref).pow(2).sum().clamp_min(1e-20)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.environ.get("MTSIDON_FAST_MODEL", "sarulab-speech/MT-Sidon"))
    parser.add_argument("--diarizer", default=os.environ.get("MTSIDON_FAST_DIARIZER", "nvidia/Nemotron-3-Diarization"))
    parser.add_argument("--refs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", default="ami120,ami30_k6,ami60")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()

    from mtsidon_fast import MTSidon
    from mtsidon_fast.audio import input_features

    m = MTSidon.from_pretrained(args.model, diarizer=args.diarizer)
    device = m.device
    one, two = torch.cuda.Stream(device), torch.cuda.Stream(device)
    report = {}
    for name in args.cases.split(","):
        d = torch.load(args.refs / f"{name}.pt")
        wave = d["wave"].to(device)
        frames = int(d["mask"].sum())
        features = input_features(wave[None])
        target, background = d["target"][:, :frames].to(device), d["background"][:, :frames].to(device)
        rows = target.size(0)
        conditioner = lambda a, b: m.conditioner(features.expand(b - a, -1, -1), target[a:b], background[a:b])  # noqa: E731
        latents = conditioner(0, rows)
        reference = m.decoder(latents)

        def both():
            return m.decoder(conditioner(0, rows))

        def at_once():  # independent work: the pass on one stream, a decode of other latents on another
            with torch.cuda.stream(one):
                z = conditioner(0, rows)
            with torch.cuda.stream(two):
                w = m.decoder(latents)
            return z, w

        def pipeline(step: int):
            waves = []
            with torch.cuda.stream(one):
                z = conditioner(0, min(step, rows))
            for a in range(0, rows, step):
                two.wait_stream(one)  # the latents of these rows
                current = z
                if a + step < rows:
                    with torch.cuda.stream(one):
                        z = conditioner(a + step, min(a + 2 * step, rows))
                with torch.cuda.stream(two):
                    waves.append(m.decoder(current))
            torch.cuda.current_stream(device).wait_stream(two)
            return torch.cat(waves)

        entry = {"rows": rows, "frames": frames}
        for step in (1, 2):
            if step < rows:
                out = pipeline(step)
                torch.cuda.synchronize()
                entry[f"pipeline of {step}: snr against the whole pass"] = snr(out, reference)
        times = {}
        for _ in range(args.rounds):
            for key, fn in (("conditioner", lambda: conditioner(0, rows)), ("decoder", lambda: m.decoder(latents)),
                            ("conditioner then decoder", both), ("conditioner and decoder at once", at_once),
                            ("pipeline of 1", lambda: pipeline(1)), ("pipeline of 2", lambda: pipeline(2)),
                            ("conditioner in single rows", lambda: [conditioner(a, a + 1) for a in range(rows)])):
                if key == "pipeline of 2" and rows <= 2 or key == "pipeline of 1" and rows <= 1:
                    continue
                times.setdefault(key, []).append(sample(fn))
        entry["times"] = {key: {"median": statistics.median(v["median"] for v in values),
                                "best": min(v["best"] for v in values)} for key, values in times.items()}
        report[name] = entry
        print(name, f"{rows} rows, {frames} frames")
        for key, value in entry.items():
            if key != "times":
                print(f"  {key}: {value}")
        for key, v in entry["times"].items():
            print(f"  {key:34s} median {v['median']:7.2f}  best {v['best']:7.2f} ms")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "probe_overlap.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
