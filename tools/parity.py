"""Compare mtsidon_fast with the reference dumps (tools/reference_dump.py), stage by stage and end to end, and time it.

    python tools/parity.py --refs <dump dir> --mode exact    # the reference's own operations, in fp32
    python tools/parity.py --refs <dump dir> --mode fast     # the default fast configuration

Prints one line per case and writes <out>/parity_<mode>.json. SNR is 10 log10(|ref|^2 / |x - ref|^2) in dB.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import time
from pathlib import Path

import torch

EXACT = dict(dtype="float32", decoder_backend="torch", diarizer_backend="torch", graphs=False, compile=False,
             fast_kernels=False)


def snr(x: torch.Tensor, ref: torch.Tensor) -> float:
    x, ref = x.double().cpu(), ref.double().cpu()
    noise = (x - ref).square().sum()
    return float("inf") if noise == 0 else float(10 * torch.log10(ref.square().sum() / noise))


def diff(x: torch.Tensor, ref: torch.Tensor) -> float:
    return float((x.double().cpu() - ref.double().cpu()).abs().max()) if x.shape == ref.shape else float("nan")


def timed(fn, repeat: int):
    out, best = None, float("inf")
    for _ in range(repeat):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return out, best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.environ.get("MTSIDON_FAST_MODEL", "sarulab-speech/MT-Sidon"))
    parser.add_argument("--diarizer", default=os.environ.get("MTSIDON_FAST_DIARIZER", "nvidia/Nemotron-3-Diarization"))
    parser.add_argument("--refs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", default="fast", choices=("exact", "fast"))
    parser.add_argument("--options", default="{}", help="JSON of from_pretrained options over the mode's")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--cases", default=None, help="comma-separated case names (default: every dump)")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--peak", type=float, default=None,
                        help="the GPU's peak operations per second for the utilization (default: an H200's FP16)")
    args = parser.parse_args()

    from mtsidon_fast import MTSidon
    from mtsidon_fast import activity as act
    from mtsidon_fast.audio import SR, frames_of, input_features, prepare

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    options = {**(EXACT if args.mode == "exact" else {}), **json.loads(args.options)}
    t0 = time.perf_counter()
    m = MTSidon.from_pretrained(args.model, diarizer=args.diarizer, **options)
    m.diarizer  # load it now
    report = {"mode": args.mode, "options": options, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
              "load_seconds": time.perf_counter() - t0, "cases": {}}
    reference = json.loads((args.refs / "times.json").read_text())["cases"]
    mean, std = m.conditioner.mean, m.conditioner.std
    from mtsidon_fast.flops import H200_FP16_DENSE

    peak = args.peak or H200_FP16_DENSE
    report["peak"] = peak
    report["work"] = {"conditioner_weights_per_frame": m.conditioner.work[0], "attention": m.conditioner.work[1:],
                      "decoder_per_frame": m.decoder.per_frame}
    print("work per frame:", json.dumps(report["work"]))
    names = args.cases.split(",") if args.cases else sorted(p.stem for p in args.refs.glob("*.pt") if p.stem != "silence")
    if (args.refs / "silence.pt").exists():
        ref_silence = torch.load(args.refs / "silence.pt")["silence"]
        report["silence_latent_max_abs_difference"] = diff(m.silence_latent(), ref_silence)
        print("silence latent: max abs difference", report["silence_latent_max_abs_difference"])
    for name in names:
        d = torch.load(args.refs / f"{name}.pt")
        raw, rate, mode = d["raw"], d["rate"], d["mode"]
        speakers = None if mode in ("detect", "given") else int(mode)
        entry = {"seconds": d["wave"].numel() / SR, "mode": mode}
        wave = prepare(raw, rate, m.device)
        entry["wave_diff"] = diff(wave, d["wave"])
        ref_wave = d["wave"].to(m.device)
        if "features" in d:  # one pass
            frames = frames_of(ref_wave.numel())
            features = input_features(ref_wave[None])
            # the reference pads an odd filter-bank frame count to a pair and masks that pair: compare its valid part
            assert frames == int(d["mask"].sum()) and frames == d["latent"].size(1)
            d["features"], d["target"], d["background"] = (d[k][..., :frames, :] if k == "features"
                                                           else d[k][:, :frames] for k in ("features", "target", "background"))
            entry["features_diff"] = diff(features[0], d["features"])
            probabilities = m.diarizer.offline(ref_wave)
            entry["probabilities_diff"] = diff(probabilities, d["probabilities"])
            ref_p = d["probabilities"].to(m.device)
            if speakers:
                target, background, channels = act.top_activity(ref_p, speakers, frames)
            else:
                target, background, channels = act.detected_activity(ref_p, frames, limit=m.max_speakers)
                if channels.numel() == 0:
                    target, background, channels = act.most_active(ref_p, frames)
            entry["activity_diff"] = max(diff(target, d["target"]), diff(background, d["background"]))
            ref_features = d["features"].to(m.device)[None]
            ref_target, ref_background = d["target"].to(m.device), d["background"].to(m.device)
            rows = ref_target.size(0)
            latent = m.conditioner(ref_features.expand(rows, -1, -1), ref_target, ref_background)
            entry["latent_diff"] = diff((latent - mean) / std, d["latent"])
            entry["latent_snr"] = snr((latent - mean) / std, d["latent"])
            ref_latent = d["latent"].to(m.device) * std + mean
            waves = m.decoder(ref_latent)[:, :ref_wave.numel()]
            ref_waves = d["waves"]
            entry["decoder_snr"] = snr(waves[:, :ref_waves.size(-1)], ref_waves[:, :waves.size(-1)])
            out = m.separate(raw, rate, speakers=speakers)
            entry["speakers"] = [int(out.tracks.size(0)), int(ref_waves.size(0))]
            if out.tracks.shape == ref_waves.shape:
                entry["snr"] = snr(out.tracks, ref_waves)
                entry["track_snr"] = [snr(a, b) for a, b in zip(out.tracks, ref_waves)]
            if mode == "given":  # the same speakers through restore(): activities given, no diarizer
                pairs = act.at_frames(ref_p)
                rest = torch.ones(pairs.size(0), dtype=torch.bool, device=pairs.device)
                rest[channels] = False
                given = m.restore(raw, rate, activities=pairs[channels], others=pairs[rest])
                entry["restore_snr"] = snr(given.tracks, ref_waves) if given.tracks.shape == ref_waves.shape else None
            # stage times of the fast path (synchronized), then end to end as a caller sees it
            stages = {}
            dev_raw = raw
            w, stages["prepare"] = timed(lambda: prepare(dev_raw, rate, m.device), args.repeat)
            f, stages["features"] = timed(lambda: input_features(w[None]), args.repeat)
            _, stages["diarizer"] = timed(lambda: m.diarizer.offline(w), args.repeat)
            z, stages["conditioner"] = timed(
                lambda: m.conditioner(f.expand(rows, -1, -1), ref_target, ref_background), args.repeat)
            _, stages["decoder"] = timed(lambda: m.decoder(z), args.repeat)
            entry["stages"] = stages
            _, entry["end_to_end"] = timed(lambda: m.separate(raw, rate, speakers=speakers), args.repeat)
            work = lambda: m.separate(raw, rate, speakers=speakers)  # noqa: E731
            if mode == "given":
                _, entry["end_to_end_given"] = timed(
                    lambda: m.restore(raw, rate, activities=pairs[channels], others=pairs[rest]), args.repeat)
        else:  # windows
            probabilities = m.diarize(raw, rate)
            ref_p = d["probabilities"]
            entry["probabilities_diff"] = diff(probabilities, ref_p)
            entry["probabilities_frames_differing"] = float(((probabilities.cpu() > 0.5) != (ref_p > 0.5)).float().mean()) \
                if probabilities.shape == ref_p.shape else None
            out = m.separate(raw, rate)
            ref_waves = d["waves"]
            entry["channels"] = [out.speakers, list(d["channels"])]
            entry["speakers"] = [int(out.tracks.size(0)), int(ref_waves.size(0))]
            if out.tracks.shape == ref_waves.shape:
                entry["snr"] = snr(out.tracks, ref_waves)
                entry["track_snr"] = [snr(a, b) for a, b in zip(out.tracks, ref_waves)]
            _, entry["end_to_end"] = timed(lambda: m.separate(raw, rate), max(2, args.repeat // 2))
            work = lambda: m.separate(raw, rate)  # noqa: E731
        entry["rtfx"] = entry["seconds"] / entry["end_to_end"]
        # utilization: the arithmetic of one call (mtsidon_fast.flops) over its time and the GPU's peak
        m.conditioner.flops = m.decoder.flops = 0
        work()
        flops = {"conditioner": m.conditioner.flops, "decoder": m.decoder.flops}
        entry["flops"] = flops
        entry["mfu"] = sum(flops.values()) / entry["end_to_end"] / peak
        runs = []  # the same call nine more times: the median says what a call takes, the best what it can take
        for _ in range(9):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            work()
            torch.cuda.synchronize()
            runs.append(time.perf_counter() - t0)
        entry["end_to_end_runs"] = sorted(runs)
        entry["end_to_end_median"] = sorted(runs)[len(runs) // 2]
        entry["mfu_median"] = sum(flops.values()) / entry["end_to_end_median"] / peak
        entry["stage_mfu"] = {k: flops[k] / entry["stages"][k] / peak for k in flops if entry.get("stages", {}).get(k)}
        m.stages = collections.Counter()  # the stages of one call as the API sees them (synchronized, so slower)
        t0 = time.perf_counter()
        kept = work()  # held during the next calls, as a caller holding its previous result would
        entry["api_stages"] = {**m.stages, "whole": time.perf_counter() - t0}
        m.stages = None
        _, entry["end_to_end_holding"] = timed(work, 3)
        del kept
        on_gpu, m.output_device = m.output_device, m.device
        _, entry["end_to_end_on_gpu"] = timed(work, 3)  # without the copy of the results to the CPU
        m.output_device = on_gpu
        ref = reference.get(name)
        if ref:
            entry["reference_end_to_end"] = ref["end_to_end"]
            entry["speedup"] = ref["end_to_end"] / entry["end_to_end"]
        report["cases"][name] = entry
        print(name, json.dumps(entry))
    report["peak_memory_gb"] = torch.cuda.max_memory_allocated() / 2**30
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"parity_{args.tag or args.mode}.json").write_text(json.dumps(report, indent=1))
    print("PARITY DONE", args.tag or args.mode)


if __name__ == "__main__":
    main()
