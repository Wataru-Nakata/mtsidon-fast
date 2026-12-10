"""Why a stage takes longer inside a call than alone: the conditioner and the decoder timed alone, right after the
other stage, and inside separate(), in alternating rounds, with medians.

    python tools/probe_stage.py --refs <dumps> --out <dir> [--cases ami120,ami30]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import time
from pathlib import Path

import torch


def sample(fn, before=None, n: int = 9) -> list[float]:
    times = []
    for _ in range(n):
        if before is not None:
            before()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.environ.get("MTSIDON_FAST_MODEL", "sarulab-speech/MT-Sidon"))
    parser.add_argument("--diarizer", default=os.environ.get("MTSIDON_FAST_DIARIZER", "nvidia/Nemotron-3-Diarization"))
    parser.add_argument("--refs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", default="ami120,ami30")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()

    from mtsidon_fast import MTSidon
    from mtsidon_fast import activity as act
    from mtsidon_fast.audio import frames_of, input_features, prepare

    m = MTSidon.from_pretrained(args.model, diarizer=args.diarizer)
    m.diarizer
    report = {}
    for name in args.cases.split(","):
        d = torch.load(args.refs / f"{name}.pt")
        raw, rate = d["raw"], d["rate"]
        wave = prepare(raw, rate, m.device)
        frames = frames_of(wave.numel())
        features = input_features(wave[None])
        probabilities = m.diarizer.offline(wave)
        target, background, _ = act.detected_activity(probabilities, frames, limit=m.max_speakers)
        rows = target.size(0)
        conditioner = lambda: m.conditioner(features.expand(rows, -1, -1), target, background)  # noqa: E731
        latents = conditioner()
        decoder = lambda: m.decoder(latents)  # noqa: E731
        call = lambda: m.separate(raw, rate)  # noqa: E731
        for _ in range(3):
            call()
        rounds = collections.defaultdict(list)
        for _ in range(args.rounds):
            rounds["conditioner alone"] += sample(conditioner)
            rounds["conditioner after a decode"] += sample(conditioner, before=decoder)
            rounds["conditioner after the diarizer"] += sample(conditioner, before=lambda: m.diarizer.offline(wave))
            rounds["conditioner and finite check"] += sample(lambda: m._finite(conditioner()))
            rounds["decoder alone"] += sample(decoder)
            rounds["decoder after a conditioner pass"] += sample(decoder, before=conditioner)
            rounds["call"] += sample(call)
            for _ in range(9):
                m.stages = collections.Counter()
                call()
                for key, value in m.stages.items():
                    rounds[f"in a call: {key}"].append(value * 1e3)
                m.stages = None
            on_gpu, m.output_device = m.output_device, m.device
            rounds["call, tracks left on the GPU"] += sample(call)
            m.output_device = on_gpu
        report[name] = {key: {"median": statistics.median(v), "best": min(v), "worst": max(v)}
                        for key, v in rounds.items()}
        print(name, f"{rows} rows, {frames} frames")
        for key, v in report[name].items():
            print(f"  {key:34s} median {v['median']:7.2f}  best {v['best']:7.2f}  worst {v['worst']:7.2f} ms")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "probe_stage.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
