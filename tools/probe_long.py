"""separate() on a recording of several hours: does a diarizer channel keep its speaker, and what does it cost?

An AMI meeting (MTSIDON_FAST_AMI, as tools/cases.py) is repeated until the recording has --hours hours, so the
same speakers come back in every repetition. For each repetition after the first, the activity of each
diarizer channel is compared with every channel's activity in the first repetition: a channel keeps its speaker
if its best match is itself. Writes <out>/long.json.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=os.environ.get("MTSIDON_FAST_MODEL", "sarulab-speech/MT-Sidon"))
    parser.add_argument("--diarizer", default=os.environ.get("MTSIDON_FAST_DIARIZER", "nvidia/Nemotron-3-Diarization"))
    parser.add_argument("--ami", default=os.environ.get("MTSIDON_FAST_AMI"))
    parser.add_argument("--meeting", default="ES2004a")
    parser.add_argument("--hours", type=float, default=2.0)
    parser.add_argument("--options", default="{}", help="JSON arguments of MTSidon.from_pretrained")
    parser.add_argument("--name", default="long")
    parser.add_argument("--timeline", type=float, default=0.0,
                        help="print each channel's seconds of speech in windows of this many seconds, for the "
                             "first two repetitions, next to the offline pass on the same window")
    args = parser.parse_args()

    import soundfile as sf

    from mtsidon_fast import MTSidon

    wave, rate = sf.read(str(Path(args.ami) / f"{args.meeting}.Mix-Headset.wav"), dtype="float32", always_2d=True)
    meeting = torch.from_numpy(wave.mean(1))
    repeats = max(2, round(args.hours * 3600 * rate / meeting.numel()))
    recording = meeting.repeat(repeats)
    seconds = recording.numel() / rate
    m = MTSidon.from_pretrained(args.model, diarizer=args.diarizer, **json.loads(args.options))
    m.separate(meeting[:rate * 200], rate)  # engines and the first graphs
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    result = m.separate(recording, rate)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    active = (result.probabilities > 0.5).float()  # [t10, 8]
    per = active.size(0) // repeats
    first = active[:per]
    present = [c for c in range(first.size(1)) if float(first[:, c].sum()) > 100.0 * 30]  # over 30 s of speech
    kept, worst, table = True, 1.0, []
    for r in range(1, repeats):
        now = active[r * per:(r + 1) * per]
        both = now.T @ first  # [8, 8] frames active in both: this repetition's channel x the first one's
        either = now.sum(0)[:, None] + first.sum(0)[None, :] - both
        overlap = both / either.clamp_min(1.0)
        row = {"repetition": r + 1, "minutes_of_speech": [round(float(x) / 6000, 1) for x in now.sum(0)]}
        for c in present:  # where the speaker of the first repetition's channel c is now
            best = int(overlap[:, c].argmax())
            row[f"speaker_of_channel_{c}"] = {"channel": best, "overlap": round(float(overlap[best, c]), 3),
                                              "overlap_on_its_own_channel": round(float(overlap[c, c]), 3)}
            kept = kept and best == c
            worst = min(worst, float(overlap[c, c]))
        table.append(row)
        print(json.dumps(row), flush=True)
    if args.timeline:
        from mtsidon_fast.audio import SR, prepare

        step = int(args.timeline * 100)
        print(f"seconds of speech per channel in windows of {args.timeline:.0f} s: streaming | offline pass on the window")
        for start in range(0, 2 * per - step + 1, step):
            window = active[start:start + step].sum(0) / 100
            line = f"  rep {start // per + 1} {start % per / 100:6.0f} s  " + " ".join(f"{float(x):5.1f}" for x in window)
            if args.timeline <= 120:
                a = int(start / 100 * rate)
                piece = prepare(recording[a:a + int(args.timeline * rate)], rate, m.device)
                offline = (m.diarizer.offline(piece) > 0.5).float().sum(0) / 100
                line += "  |  " + " ".join(f"{float(x):5.1f}" for x in offline) + \
                        f"  | total {float(window.sum()):5.1f} vs {float(offline.sum()):5.1f}"
            print(line, flush=True)
    energy = result.tracks.pow(2).mean(1).sqrt()
    report = {
        "meeting": args.meeting, "repeats": repeats, "hours": seconds / 3600, "seconds_to_restore": elapsed,
        "times_real_time": seconds / elapsed, "tracks": list(result.tracks.shape),
        "speakers": [int(s) for s in result.speakers], "channels_with_speech_in_the_first_repetition": present,
        "every_channel_keeps_its_speaker": kept, "least_overlap_with_the_first_repetition": worst,
        "repetitions": table, "minutes_of_speech_in_the_first_repetition": [round(float(x) / 6000, 1) for x in first.sum(0)],
        "track_rms": [float(e) for e in energy], "finite": bool(torch.isfinite(result.tracks).all()),
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
        "reserved_gb": torch.cuda.memory_reserved() / 2**30, "graphs": len(m.conditioner._graphs),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.json").write_text(json.dumps(report, indent=1))
    print("long recording:", json.dumps(report), flush=True)
    print("LONG DONE: every channel keeps its speaker" if kept else "LONG DONE: channels change speakers")
    raise SystemExit(0 if report["finite"] else 1)


if __name__ == "__main__":
    main()
