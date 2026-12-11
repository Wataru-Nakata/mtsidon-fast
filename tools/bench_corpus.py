"""One pass over a corpus of utterances of many lengths: what the calls cost before their shapes have repeated.

tools/bench_batch.py times a batch that is repeated, so every CUDA graph and TensorRT context is there. A corpus
is different: most calls meet lengths they have not seen. This restores LibriSpeech utterances of 4 to 18 s in
their order, by single calls or N per separate_batch call, and reports each segment of the corpus on its own:
seconds, times real time, and milliseconds per input in each stage.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import time
from pathlib import Path

import torch

from quality import utterances


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.environ.get("MTSIDON_FAST_MODEL", "sarulab-speech/MT-Sidon"))
    parser.add_argument("--diarizer", default=os.environ.get("MTSIDON_FAST_DIARIZER", "nvidia/Nemotron-3-Diarization"))
    parser.add_argument("--librispeech", default=os.environ.get("MTSIDON_FAST_LIBRISPEECH"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", default="corpus")
    parser.add_argument("--options", default="{}")
    parser.add_argument("--batch", type=int, default=0, help="inputs per separate_batch call (0: single calls)")
    parser.add_argument("--utterances", type=int, default=1000)
    parser.add_argument("--segment", type=int, default=200, help="utterances per reported segment")
    parser.add_argument("--stages", action="store_true", help="also time the stages (synchronizes: slower)")
    parser.add_argument("--sort", action="store_true", help="the corpus sorted by length, as a caller can do")
    parser.add_argument("--capture-after", type=int, default=None, help="Conditioner.capture_after")
    args = parser.parse_args()

    import soundfile as sf

    from mtsidon_fast import MTSidon

    items = utterances(Path(args.librispeech), args.utterances)
    waves = [torch.from_numpy(sf.read(str(u["path"]), dtype="float32")[0]) for u in items]
    if args.sort:
        waves.sort(key=lambda w: w.numel())
    m = MTSidon.from_pretrained(args.model, diarizer=args.diarizer, **json.loads(args.options))
    m.separate(waves[0][:16000 * 3], 16000)  # engines
    if args.capture_after is not None:
        m.conditioner.capture_after = args.capture_after

    def contexts():
        d = m.diarizer
        return sum(len(e.contexts) for e in (d._offline, d._batched) if e is not None)

    rows = []
    for start in range(0, len(waves), args.segment):
        part = waves[start:start + args.segment]
        audio = sum(w.numel() for w in part) / 16000
        m.stages = collections.Counter() if args.stages else None
        calls = []
        torch.cuda.synchronize()
        begin = time.perf_counter()
        size = args.batch or 1
        for a in range(0, len(part), size):
            t0 = time.perf_counter()
            if args.batch:
                m.separate_batch(part[a:a + size], 16000)
            else:
                m.separate(part[a], 16000)
            torch.cuda.synchronize()
            calls.append(time.perf_counter() - t0)
        seconds = time.perf_counter() - begin
        calls.sort()
        row = {"utterances": [start, start + len(part)], "audio_seconds": audio, "seconds": seconds,
               "times_real_time": audio / seconds, "ms_per_input": 1e3 * seconds / len(part),
               "median_call_ms": 1e3 * calls[len(calls) // 2], "slowest_call_ms": 1e3 * calls[-1],
               "graphs": len(m.conditioner._graphs), "shapes_seen_once": len(m.conditioner._seen),
               "diarizer_contexts": contexts()}
        if args.stages:
            row["stage_ms_per_input"] = {k: round(1e3 * v / len(part), 3) for k, v in m.stages.items()}
        m.stages = None
        rows.append(row)
        print(json.dumps(row), flush=True)
    extra = {}
    d = m.diarizer
    if args.batch and d._batched is not None:  # what a shape's first pass costs the diarizer's engine
        def passes(rows, frames, count=3):
            pres = [torch.zeros(1, frames, d.model.cfg.d_model, device=m.device)] * rows
            times = []
            for _ in range(count):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                d._run(d._batched, pres, lambda t: t)
                torch.cuda.synchronize()
                times.append(1e3 * (time.perf_counter() - t0))
            return times
        extra = {"engine_pass_ms_16x1000_first_second_third": passes(16, 1000),
                 "engine_pass_ms_8x900_first_second_third": passes(8, 900)}
        print(json.dumps(extra), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.json").write_text(json.dumps({"batch": args.batch, "segments": rows, **extra}, indent=1))
    print(f"CORPUS DONE {args.name}")


if __name__ == "__main__":
    main()
