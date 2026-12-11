"""Several inputs in one call (separate_batch) against one call per input (separate), for every speaker count.

    python tools/bench_batch.py --out <dir>            # the timings, in the default configuration
    python tools/bench_batch.py --out <dir> --check    # in float32: a batch gives what the single calls give

The inputs are windows of an AMI meeting (MTSIDON_FAST_AMI) of different lengths, and LibriSpeech utterances
(MTSIDON_FAST_LIBRISPEECH): not copies of one clip, so that the padding of a batch is part of what is measured.

Timings, for 1 to 8 speakers known (`speakers=K`), on 16 windows of 3-10 s and on 8 windows of 20-30 s: the time
of the calls one by one and of the one batch call (median of --repeat runs after two warm-up runs; the first run,
which captures the CUDA graphs of the new shapes, is reported apart), the utilization of the batch call, the
convolutions that left their TensorRT engines (there must be none), and how far a batch result is from the single
call's. Then a batch with 1 to 8 speakers mixed, batches of detected speakers, and the conditioner alone for every
row count: one pass padded to the next bucket against several passes, and what the default rule chooses.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


def clips(path: Path, count: int, low: float, high: float, start: float = 200.0, step: float = 37.0):
    """`count` windows of a recording, their durations spread over [low, high] seconds -> (waves [N], rate)."""
    import soundfile as sf

    info = sf.info(str(path))
    rate = info.samplerate
    out = []
    for i in range(count):
        seconds = low + (high - low) * ((i * 0.6180339887) % 1.0)
        begin = (start + step * i) % (info.duration - seconds - 1.0)
        wave, _ = sf.read(str(path), start=int(begin * rate), frames=int(seconds * rate),
                          dtype="float32", always_2d=True)
        out.append(torch.from_numpy(wave.mean(1)))
    return out, rate


def snr(x: torch.Tensor, ref: torch.Tensor) -> float:
    x, ref = x.double().cpu(), ref.double().cpu()
    noise = (x - ref).square().sum()
    return 200.0 if noise == 0 else float(10 * torch.log10(ref.square().sum() / noise))


def clock(fn, repeat: int):
    """-> (result, seconds of the first run, best and median of `repeat` runs after one more warm-up run)."""
    def once():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        return out, time.perf_counter() - t0

    _, first = once()
    once()
    runs = []
    for _ in range(repeat):
        out, seconds = once()
        runs.append(seconds)
    return out, first, min(runs), statistics.median(runs)


def fallbacks(m) -> int:
    return sum(getattr(module, "fallbacks", 0) for module in m.decoder.module.modules()) \
        if hasattr(m.decoder, "module") else 0


def agreement(singles, batch) -> dict:
    """How far the batch's results are from the single calls': speakers chosen, probabilities, waveforms."""
    same = [a.speakers == b.speakers for a, b in zip(singles, batch)]
    levels = [snr(b.tracks, a.tracks) for a, b, ok in zip(singles, batch, same)
              if ok and a.tracks.shape == b.tracks.shape and a.tracks.numel()]
    probabilities = [float((a.probabilities - b.probabilities).abs().max()) for a, b in zip(singles, batch)
                     if a.probabilities is not None and a.probabilities.shape == b.probabilities.shape]
    return {"inputs": len(same), "same_speakers": sum(same), "compared": len(levels),
            "snr_min": min(levels) if levels else None, "snr_median": statistics.median(levels) if levels else None,
            "probabilities_max_diff": max(probabilities) if probabilities else None}


def compare(m, waves, rate, speakers, repeat: int, peak: float, chunk: int | None = None, stages: bool = False):
    """One call per input against one batch call (or one per `chunk` inputs) on the same inputs."""
    known = speakers if isinstance(speakers, list) else [speakers] * len(waves)
    chunk = chunk or len(waves)

    def single():
        return [m.separate(w, rate, speakers=k) for w, k in zip(waves, known)]

    def batch():
        return [r for a in range(0, len(waves), chunk)
                for r in m.separate_batch(waves[a:a + chunk], rate, speakers=known[a:a + chunk])]

    seconds = sum(w.numel() for w in waves) / rate
    singles, _, single_best, single_median = clock(single, repeat)
    before = fallbacks(m)
    results, first, best, median = clock(batch, repeat)
    m.conditioner.flops = m.decoder.flops = 0
    batch()
    flops = m.conditioner.flops + m.decoder.flops
    rows = sum(int(r.tracks.size(0)) for r in results)
    entry = {"inputs": len(waves), "rows": rows, "audio_seconds": seconds, "chunk": chunk,
             "single": single_median, "single_best": single_best, "batch": median, "batch_best": best,
             "batch_first": first, "speedup": single_median / median, "per_input_ms": 1e3 * median / len(waves),
             "single_per_input_ms": 1e3 * single_median / len(waves), "per_row_ms": 1e3 * median / max(rows, 1),
             "rtfx": seconds / median, "flops": flops, "mfu": flops / median / peak,
             "mfu_single": flops / single_median / peak, "fallbacks": fallbacks(m) - before,
             "agreement": agreement(singles, results)}
    if stages:
        for name, fn in (("stages_single", single), ("stages_batch", batch)):
            m.stages = collections.Counter()
            fn()
            entry[name] = {k: 1e3 * v / len(waves) for k, v in m.stages.items()}
            m.stages = None
    return entry


def show(name: str, e: dict) -> None:
    a = e["agreement"]
    print(f"{name:26s} {e['inputs']:3d} inputs {e['rows']:4d} rows {e['audio_seconds']:7.1f} s | one by one "
          f"{e['single_per_input_ms']:7.2f} ms/input | batch {e['per_input_ms']:7.2f} ms/input "
          f"({e['per_row_ms']:6.2f} ms/row, first {1e3 * e['batch_first']:7.0f} ms) | x{e['speedup']:.2f} | "
          f"{e['rtfx']:6.0f}x real time | MFU {100 * e['mfu']:.1f} % (one by one {100 * e['mfu_single']:.1f} %) | "
          f"fallbacks {e['fallbacks']} | same speakers {a['same_speakers']}/{a['inputs']}, "
          f"SNR min {a['snr_min'] if a['snr_min'] is None else round(a['snr_min'], 1)} dB", flush=True)
    for key in ("stages_single", "stages_batch"):
        if key in e:
            print("   ", key, " ".join(f"{k} {v:.2f}" for k, v in e[key].items()), "(ms per input)", flush=True)


def rows_sweep(m, repeat: int) -> dict:
    """The conditioner alone on R rows of T frames: one pass padded to the next bucket, several passes of
    bucket sizes, and the default rule."""
    conditioner = m.conditioner
    default = conditioner.pass_frames
    generator = torch.Generator(device="cuda").manual_seed(0)
    out = {}
    for frames in (150, 500, 1500):
        most = conditioner.rows_for(frames)
        for rows in [r for r in (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64) if r <= most]:
            features = torch.randn(rows, frames, conditioner.width, device="cuda", generator=generator)
            target = (torch.rand(rows, frames, device="cuda", generator=generator) > 0.5).float()
            background = (torch.rand(rows, frames, device="cuda", generator=generator) > 0.5).float()
            entry = {}
            for name, value in (("padded", 10**9), ("split", 0), ("rule", default)):
                conditioner.pass_frames = value
                entry[name + "_passes"] = conditioner._parts(rows, frames)
                entry[name] = clock(lambda: conditioner(features, target, background), repeat)[3]
            conditioner.pass_frames = default
            entry["rule_is_fastest"] = entry["rule"] <= 1.03 * min(entry["padded"], entry["split"])
            out[f"{frames}x{rows}"] = entry
            print(f"conditioner {frames:5d} frames x {rows:2d} rows: padded {1e3 * entry['padded']:7.2f} ms "
                  f"{entry['padded_passes']}, split {1e3 * entry['split']:7.2f} ms {entry['split_passes']}, rule "
                  f"{1e3 * entry['rule']:7.2f} ms {entry['rule_passes']} ({1e3 * entry['rule'] / rows:.2f} ms/row)"
                  f"{'' if entry['rule_is_fastest'] else '  <-- not the fastest'}", flush=True)
    return out


def diarizer_times(m, waves, rate: int, repeat: int) -> dict:
    """Where the diarizer's time goes on inputs of different lengths: the front end of each input, the encoder
    on one shape again and again, on a new shape at every call, and the whole offline pass one by one and
    together."""
    from mtsidon_fast.audio import prepare

    diarizer = m.diarizer
    prepared = [prepare(w, rate, m.device) for w in waves]

    def timed(fn):
        fn()
        runs = []
        for _ in range(repeat):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            runs.append(time.perf_counter() - t0)
        return 1e3 * statistics.median(runs) / len(prepared)

    pres = [diarizer._pre_encode(w) for w in prepared]
    out = {"front_end": timed(lambda: [diarizer._pre_encode(w) for w in prepared]),
           "offline_one_by_one": timed(lambda: [diarizer.offline(w) for w in prepared]),
           "offline_many": timed(lambda: diarizer.offline_many(prepared))}
    if diarizer.backend == "trt":
        encoder = diarizer._offline_encoder()
        out["encoder_new_shape_each_call"] = timed(lambda: [encoder(p) for p in pres])
        out["encoder_same_shape"] = timed(lambda: [encoder(pres[0]) for _ in pres])
        out["encoder_frames"] = sorted(int(p.size(1)) for p in pres)
    print("diarizer, ms per input:", json.dumps(out), flush=True)
    return out


def decoder_times(m, repeat: int) -> dict:
    """What a new input shape costs the decoder: latents of 16 lengths (3-10 s), each decoded after a decode of
    another length ("new_shape") and after a decode of its own length ("same_shape"), with 1 and with 4 rows;
    and the 16 single rows in one many() call."""
    generator = torch.Generator(device="cpu").manual_seed(0)
    frames = [150 + 23 * i for i in range(16)]
    out, width = {"frames": frames}, m.conditioner.mean.numel()
    for rows in (1, 4):
        zs = [(torch.randn(rows, n, width, generator=generator).to(m.device) * m.conditioner.std
               + m.conditioner.mean) for n in frames]

        def timed(z, before):
            runs = []
            for _ in range(repeat):
                m.decoder(before)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                m.decoder(z)
                torch.cuda.synchronize()
                runs.append(time.perf_counter() - t0)
            return statistics.median(runs)

        for z in zs:
            m.decoder(z)
        out[f"rows{rows}_new_shape"] = 1e3 * statistics.mean(timed(z, zs[i - 1]) for i, z in enumerate(zs))
        out[f"rows{rows}_same_shape"] = 1e3 * statistics.mean(timed(z, z) for z in zs)
        if rows == 1:
            singles = [z[0] for z in zs]
            m.decoder.many(singles)
            runs = []
            for _ in range(repeat):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                m.decoder.many(singles)
                torch.cuda.synchronize()
                runs.append(time.perf_counter() - t0)
            out["rows1_many"] = 1e3 * statistics.median(runs) / len(singles)
    print("decoder, ms per decode:", json.dumps(out), flush=True)
    return out


def patch_eviction(conditioner, variant: str, limit: int) -> None:
    """For finding what goes wrong when the conditioner drops a CUDA graph: hold at most `limit` graphs and, for
    the entry that leaves, "drop" everything (what the conditioner does), "graveyard": keep everything alive,
    "keep_tensors": destroy the graph only, "keep_graph": free its buffers and output only, "sync": synchronize
    first, "no_empty_cache": drop, with torch.cuda.empty_cache (called when a capture begins) disabled,
    "keep_tensors_no_empty_cache": both, "default": the conditioner's own rule with this limit."""
    if variant == "default":
        conditioner.max_graphs = limit
        return
    original, grave = conditioner._entry, []
    conditioner.max_graphs = 10**9
    if variant.endswith("no_empty_cache"):
        torch.cuda.empty_cache = lambda: None

    def entry(rows, frames):
        new = (rows, frames) not in conditioner._graphs
        print(f"  graph {'captured' if new else 'replayed'}: {rows} rows x {frames} frames", file=sys.stderr, flush=True)
        out = original(rows, frames)
        while len(conditioner._graphs) > limit:
            if variant == "sync":
                torch.cuda.synchronize()
            _, (graph, buffers, output) = conditioner._graphs.popitem(last=False)
            if variant == "graveyard":
                grave.append((graph, buffers, output))
            elif variant.startswith("keep_tensors"):
                grave.append((buffers, output))
            elif variant == "keep_graph":
                grave.append(graph)
        return out

    conditioner._entry = entry


def check(m, ami: Path, repeat: int) -> int:
    """In float32 a batch gives what the single calls give: the same speakers, the waveforms to rounding."""
    short, rate = clips(ami, 12, 3.0, 30.0)
    failures = 0
    for name, speakers in (("detected", None), ("known", [1 + i % 8 for i in range(len(short))])):
        known = speakers or [None] * len(short)
        singles = [m.separate(w, rate, speakers=k) for w, k in zip(short, known)]
        batch = m.separate_batch(short, rate, speakers=speakers)
        a = agreement(singles, batch)
        activities = [r.activities for r in batch]  # restore_batch against restore, on these activities
        given = m.restore_batch(short, rate, activities)
        again = [snr(g.tracks, m.restore(w, rate, a).tracks) for g, w, a in zip(given, short, activities)]
        ok = (a["same_speakers"] == a["inputs"] and a["compared"] > 0 and a["snr_min"] > 50
              and a["probabilities_max_diff"] < 1e-3 and min(again) > 50)
        failures += not ok
        print(f"check {name}: {json.dumps(a)} restore_batch SNR min {min(again):.1f} dB -> {'ok' if ok else 'FAILED'}",
              flush=True)
    return failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.environ.get("MTSIDON_FAST_MODEL", "sarulab-speech/MT-Sidon"))
    parser.add_argument("--diarizer", default=os.environ.get("MTSIDON_FAST_DIARIZER", "nvidia/Nemotron-3-Diarization"))
    parser.add_argument("--ami", default=os.environ.get("MTSIDON_FAST_AMI"))
    parser.add_argument("--librispeech", default=os.environ.get("MTSIDON_FAST_LIBRISPEECH"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--options", default="{}")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--only", default=None, help="comma-separated sections: rows, speakers, mixed, detect")
    parser.add_argument("--speakers", default="1,2,3,4,5,6,7,8", help="the speaker counts of the speakers section")
    parser.add_argument("--sets", default="short,long", help="the input sets of the speakers section")
    parser.add_argument("--max-graphs", type=int, default=None, help="the conditioner's limit on held CUDA graphs")
    parser.add_argument("--evict", default=None, help="a variant of patch_eviction, with --max-graphs as its limit")
    args = parser.parse_args()

    from mtsidon_fast import MTSidon
    from mtsidon_fast.flops import H200_FP16_DENSE

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    options = json.loads(args.options)
    if args.check:
        options = {"dtype": "float32", "decoder_dtype": "float32", "diarizer_dtype": "float32", "compile": False,
                   **options}
    m = MTSidon.from_pretrained(args.model, diarizer=args.diarizer, **options)
    m.diarizer  # load it now
    if args.max_graphs:
        m.conditioner.max_graphs = args.max_graphs
    if args.evict:
        patch_eviction(m.conditioner, args.evict, args.max_graphs or 16)
    meeting = Path(args.ami) / "ES2004a.Mix-Headset.wav"
    if args.check:
        failures = check(m, meeting, args.repeat)
        print("BATCH CHECK DONE" if not failures else f"BATCH CHECK FAILED ({failures})")
        raise SystemExit(1 if failures else 0)

    sections = set(args.only.split(",")) if args.only else {"rows", "diarizer", "decoder", "speakers", "mixed", "detect"}
    peak = H200_FP16_DENSE
    report = {"options": options, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "peak": peak}
    short, rate = clips(meeting, 16, 3.0, 10.0)
    long, _ = clips(meeting, 8, 20.0, 30.0)
    if "rows" in sections:
        report["rows"] = rows_sweep(m, args.repeat)
    if "diarizer" in sections:
        report["diarizer"] = diarizer_times(m, short, rate, args.repeat)
    if "decoder" in sections:
        report["decoder"] = decoder_times(m, args.repeat)
    if "speakers" in sections:
        report["speakers"] = {}
        for label, waves in [("3-10 s", short)] * ("short" in args.sets) + [("20-30 s", long)] * ("long" in args.sets):
            for k in [int(k) for k in args.speakers.split(",")]:
                entry = compare(m, waves, rate, k, args.repeat, peak, stages=k in (1, 4))
                report["speakers"][f"{label} k{k}"] = entry
                show(f"{label}, {k} speakers", entry)
    if "mixed" in sections:
        mixed, _ = clips(meeting, 16, 3.0, 30.0)
        entry = compare(m, mixed, rate, [1 + i % 8 for i in range(len(mixed))], args.repeat, peak, stages=True)
        report["mixed"] = entry
        show("3-30 s, 1-8 speakers", entry)
    if "detect" in sections:
        report["detect"] = {}
        for label, waves in (("3-10 s detected", short), ("20-30 s detected", long)):
            entry = compare(m, waves, rate, None, args.repeat, peak, stages=True)
            report["detect"][label] = entry
            show(label, entry)
        if args.librispeech:
            import soundfile as sf

            from quality import utterances

            items = utterances(Path(args.librispeech), 64)
            waves = [torch.from_numpy(sf.read(str(u["path"]), dtype="float32")[0]) for u in items]
            for chunk in (8, 16, 64):
                entry = compare(m, waves, 16000, None, args.repeat, peak, chunk=chunk, stages=chunk == 64)
                report["detect"][f"librispeech {chunk} per call"] = entry
                show(f"LibriSpeech, {chunk} per call", entry)
    report["peak_memory_gb"] = torch.cuda.max_memory_allocated() / 2**30
    report["reserved_memory_gb"] = torch.cuda.memory_reserved() / 2**30
    report["graphs"] = len(m.conditioner._graphs)
    print(f"peak memory {report['peak_memory_gb']:.1f} GB allocated, {report['reserved_memory_gb']:.1f} GB reserved, "
          f"{report['graphs']} graphs held")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "bench_batch.json").write_text(json.dumps(report, indent=1))
    print("BATCH BENCH DONE")


if __name__ == "__main__":
    main()
