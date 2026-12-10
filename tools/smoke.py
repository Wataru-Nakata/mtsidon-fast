"""The user-facing paths, end to end on a GPU: the command line in its three forms, restore() with a given
diarization on a short and on a long input, and from_pretrained() with its defaults (the Hugging Face Hub).

    python tools/smoke.py --out outputs/smoke --scratch /tmp/smoke [--no-hub]

Uses the inputs of tools/cases.py. MTSIDON_FAST_MODEL and MTSIDON_FAST_DIARIZER, when set, are the local copies
used for everything but the Hub check."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from cases import cases

MODEL = os.environ.get("MTSIDON_FAST_MODEL", "sarulab-speech/MT-Sidon")
DIARIZER = os.environ.get("MTSIDON_FAST_DIARIZER", "nvidia/Nemotron-3-Diarization")
checks: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    checks.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def snr(a: torch.Tensor, b: torch.Tensor) -> float:
    n = min(a.size(-1), b.size(-1))
    a, b = a[..., :n].double(), b[..., :n].double()
    return float(10 * torch.log10(a.pow(2).sum().clamp_min(1e-20) / (a - b).pow(2).sum().clamp_min(1e-20)))


def cut(case: dict, path: Path) -> Path:
    rate = sf.info(str(case["path"])).samplerate
    wave, _ = sf.read(str(case["path"]), start=int(case["start"] * rate), frames=int(case["dur"] * rate),
                      dtype="float32", always_2d=True)
    sf.write(str(path), wave.mean(1), rate, subtype="PCM_16")
    return path


def write_rttm(activities: torch.Tensor, path: Path, name: str, period: float = 0.02) -> None:
    lines = []
    for k, row in enumerate((activities > 0.5).tolist()):
        start = None
        for t, on in enumerate(row + [False]):
            if on and start is None:
                start = t
            elif not on and start is not None:
                lines.append(f"SPEAKER {name} 1 {start * period:.3f} {(t - start) * period:.3f} <NA> <NA> s{k} <NA> <NA>")
                start = None
    path.write_text("\n".join(lines) + "\n")


def cli(out: Path, *arguments: str) -> tuple[torch.Tensor, dict]:
    command = [sys.executable, "-m", "mtsidon_fast.cli", *arguments, "--out", str(out), "--model", MODEL,
               "--diarizer", DIARIZER, "--subtype", "FLOAT"]
    done = subprocess.run(command, capture_output=True, text=True)
    print(done.stdout[-400:], done.stderr[-1500:] if done.returncode else "", flush=True)
    if done.returncode:
        raise RuntimeError(f"the command line failed with {done.returncode}")
    summary = json.loads(next(out.glob("*.json")).read_text())
    tracks = [torch.from_numpy(sf.read(str(out / t["file"]), dtype="float32")[0]) for t in summary["tracks"]]
    return (torch.stack(tracks) if tracks else torch.zeros(0, 0)), summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--no-hub", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    by_name = {case["name"]: case for case in cases("ami30,ami300")}
    short, long = cut(by_name["ami30"], args.scratch / "short.wav"), cut(by_name["ami300"], args.scratch / "long.wav")

    from mtsidon_fast import MTSidon, read_rttm

    model = MTSidon.from_pretrained(MODEL, diarizer=DIARIZER)

    # ---- a short input: separate(), then restore() with what the diarizer found, as activities and as segments
    separated = model.separate(short)
    speakers = separated.tracks.size(0)
    check("separate: short input", speakers >= 1 and bool(torch.isfinite(separated.tracks).all()),
          f"{speakers} speaker(s), {separated.tracks.size(-1) / 24000:.2f} s")
    activities = separated.activities.float().cpu()
    np.save(args.scratch / "activities.npy", activities.numpy())
    write_rttm(activities, args.scratch / "short.rttm", "short")
    given = model.restore(short, activities=activities)
    from_segments = model.restore(short, segments=read_rttm(args.scratch / "short.rttm"))
    for name, result in (("activities", given), ("segments", from_segments)):
        check(f"restore: short input, {name}", result.tracks.shape == separated.tracks.shape
              and bool(torch.isfinite(result.tracks).all()),
              f"against separate(): {[round(snr(a, b), 1) for a, b in zip(separated.tracks, result.tracks)]} dB")

    # ---- the command line, each form against the same call made here
    for name, extra, reference in (
            ("default", (), separated.tracks),
            ("--rttm", ("--rttm", str(args.scratch / "short.rttm")), from_segments.tracks),
            ("--activities", ("--activities", str(args.scratch / "activities.npy"), "--frame-seconds", "0.02"),
             given.tracks)):
        try:
            tracks, summary = cli(args.scratch / f"cli_{name.strip('-')}", str(short), *extra)
            values = [round(snr(a, b), 1) for a, b in zip(reference, tracks)]
            check(f"command line: {name}", tracks.shape == reference.shape and min(values, default=0) > 30,
                  f"{tracks.size(0)} file(s), against the call: {values} dB, {summary['seconds']:.1f} s")
        except Exception as error:  # noqa: BLE001
            check(f"command line: {name}", False, repr(error)[:300])

    # ---- a long input with a given diarization: 30 s windows
    whole = model.separate(long)
    channels = list(whole.speakers)
    probabilities = whole.probabilities.float().cpu()
    given_long = (probabilities[:, channels] > 0.5).float().T.contiguous()  # [K, frames at 10 ms]
    half = given_long.size(1) // 2
    edited = given_long.clone()
    edited[0, :half] = 0  # speaker 0 absent from the first half, speaker 1 from the second
    if len(channels) > 1:
        edited[1, half:] = 0
    t0 = time.perf_counter()
    restored = model.restore(long, activities=edited, frame_seconds=0.01)
    seconds = time.perf_counter() - t0
    samples = restored.tracks.size(-1)
    duration = sf.info(str(long)).duration
    check("restore: long input, shape", restored.tracks.size(0) == len(channels) and samples % 480 == 0
          and abs(samples / 24000 - duration) < 0.03, f"{tuple(restored.tracks.shape)} for {duration:.2f} s, {seconds:.2f} s")
    check("restore: long input, finite", bool(torch.isfinite(restored.tracks).all()),
          f"peak {float(restored.tracks.abs().max()):.3f}")
    margin = 30 * 24000  # a window may straddle the middle
    quiet = [float(restored.tracks[0, :samples // 2 - margin].abs().max())]
    loud = [float(restored.tracks[0, samples // 2 + margin:].abs().max())]
    if len(channels) > 1:
        quiet.append(float(restored.tracks[1, samples // 2 + margin:].abs().max()))
        loud.append(float(restored.tracks[1, :samples // 2 - margin].abs().max()))
    check("restore: long input, silent where a speaker is not active", max(quiet) < 1e-3 and min(loud) > 0.05,
          f"peaks where absent {[f'{v:.1e}' for v in quiet]}, where present {[round(v, 3) for v in loud]}")
    full = model.restore(long, activities=given_long, frame_seconds=0.01)
    check("restore: long input, against separate()", full.tracks.shape[0] == whole.tracks.shape[0],
          f"{[round(snr(a, b), 1) for a, b in zip(whole.tracks, full.tracks)]} dB (the two calls choose the speakers "
          f"of a window differently)")
    one = model.restore(long, activities=given_long[:1], frame_seconds=0.01, others=given_long[1:])
    check("restore: long input, others=", one.tracks.size(0) == 1 and bool(torch.isfinite(one.tracks).all()),
          f"against the row of the full call: {snr(full.tracks[0], one.tracks[0]):.1f} dB")

    # ---- the defaults: weights and diarizer from the Hugging Face Hub
    if not args.no_hub:
        try:
            t0 = time.perf_counter()
            hub = MTSidon.from_pretrained()
            result = hub.separate(short)
            values = [round(snr(a, b), 1) for a, b in zip(separated.tracks, result.tracks)]
            check("from_pretrained(): the Hub's weights and diarizer", result.tracks.shape == separated.tracks.shape
                  and min(values, default=0) > 30, f"against the local copies: {values} dB, "
                  f"{time.perf_counter() - t0:.0f} s with the downloads")
        except Exception as error:  # noqa: BLE001
            check("from_pretrained(): the Hub's weights and diarizer", False, repr(error)[:400])

    (args.out / "smoke.json").write_text(json.dumps(
        [{"check": name, "ok": ok, "detail": detail} for name, ok, detail in checks], indent=1))
    failed = [name for name, ok, _ in checks if not ok]
    print(f"SMOKE DONE: {len(checks) - len(failed)} passed, {len(failed)} failed {failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
