"""Why the streaming diarizer's first ten minutes differ from the rest of a long recording.

nemotron_diar_trt computes the features of inputs longer than 600 s in 600 s pieces. This compares those
features with the ones of a single front-end call, and the streaming pass on both (and on a recording that
starts 300 s later): each channel's seconds of speech in windows of 60 s.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch


def timeline(probabilities: torch.Tensor, seconds: float, step: int = 6000) -> list[str]:
    active = (probabilities > 0.5).float()
    out = []
    for start in range(0, min(active.size(0), int(seconds * 100)) - step + 1, step):
        window = active[start:start + step].sum(0) / 100
        out.append(" ".join(f"{float(x):5.1f}" for x in window[:6]))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.environ.get("MTSIDON_FAST_MODEL", "sarulab-speech/MT-Sidon"))
    parser.add_argument("--diarizer", default=os.environ.get("MTSIDON_FAST_DIARIZER", "nvidia/Nemotron-3-Diarization"))
    parser.add_argument("--ami", default=os.environ.get("MTSIDON_FAST_AMI"))
    parser.add_argument("--meeting", default="ES2004a")
    args = parser.parse_args()

    import soundfile as sf
    from nemotron_diar_trt.features import compute_features

    from mtsidon_fast import MTSidon
    from mtsidon_fast.audio import FEATURE_RATE, SR, prepare, resample, scale_peak

    wave, rate = sf.read(str(Path(args.ami) / f"{args.meeting}.Mix-Headset.wav"), dtype="float32", always_2d=True)
    meeting = torch.from_numpy(wave.mean(1))
    m = MTSidon.from_pretrained(args.model, diarizer=args.diarizer)
    d = m.diarizer
    streamer = d._streamer()
    print("feature chunk:", streamer.feature_chunk, "samples; meeting:", meeting.numel() / rate, "s")

    def run(recording, label, chunk=None):
        prepared = prepare(recording, rate, m.device)
        prepared = prepared[:prepared.numel() // 480 * 480]
        kept = streamer.feature_chunk
        if chunk is not None:
            streamer.feature_chunk = chunk
        try:
            probabilities = d.streaming(prepared)
        finally:
            streamer.feature_chunk = kept
        lines = timeline(probabilities, 1200.0)
        print(f"== {label}: seconds of speech per channel (0-5) every 60 s")
        return prepared, lines

    twice = meeting.repeat(2)
    prepared, pieces = run(twice, "features in 600 s pieces (the package's default)")
    _, whole = run(twice, "features in one call", chunk=1 << 62)
    _, later = run(twice[300 * rate:], "features in 600 s pieces, the recording starting 300 s later")
    _, short = run(meeting[:590 * rate], "the first 590 s alone (one front-end call)")
    for i in range(len(pieces)):
        print(f"  {60 * i:5d} s  pieces {pieces[i]}  |  one call {whole[i]}  |  300 s later {later[i] if i < len(later) else ''}"
              f"  |  590 s alone {short[i] if i < len(short) else ''}")

    wave16 = scale_peak(resample(prepared.float(), SR, FEATURE_RATE))
    a = compute_features(d.model.frontend, wave16, streamer.feature_chunk)
    b = compute_features(d.model.frontend, wave16, 1 << 62)
    print("features:", tuple(a.shape), tuple(b.shape))
    per = 60000  # feature frames (10 ms) in 600 s
    for start in range(0, min(a.size(1), b.size(1)), per):
        x, y = a[:, start:start + per], b[:, start:start + per]
        n = min(x.size(1), y.size(1))
        print(f"  features of {start / 100:6.0f} s on: largest difference {float((x[:, :n] - y[:, :n]).abs().max()):.3e}, "
              f"mean level pieces {float(x.mean()):.3f} one call {float(y.mean()):.3f}")
    print("STREAM PROBE DONE")


if __name__ == "__main__":
    main()
