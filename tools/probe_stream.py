"""The streaming diarizer on a long recording: does the wrapper hand it the waveform it should?

`Diarizer.streaming` resamples on the GPU and hands the result to nemotron_diar_trt, which works on a CUDA
stream of its own. This compares its probabilities, over several calls, with the ones the package gives for the
same 16 kHz waveform handed over from the CPU (no other stream involved).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.environ.get("MTSIDON_FAST_MODEL", "sarulab-speech/MT-Sidon"))
    parser.add_argument("--diarizer", default=os.environ.get("MTSIDON_FAST_DIARIZER", "nvidia/Nemotron-3-Diarization"))
    parser.add_argument("--ami", default=os.environ.get("MTSIDON_FAST_AMI"))
    parser.add_argument("--meeting", default="ES2004a")
    parser.add_argument("--options", default="{}", help="JSON options of MTSidon.from_pretrained")
    args = parser.parse_args()

    import json

    import soundfile as sf

    from mtsidon_fast import MTSidon
    from mtsidon_fast.audio import FEATURE_RATE, SR, prepare, resample, scale_peak

    wave, rate = sf.read(str(Path(args.ami) / f"{args.meeting}.Mix-Headset.wav"), dtype="float32", always_2d=True)
    meeting = torch.from_numpy(wave.mean(1))
    m = MTSidon.from_pretrained(args.model, diarizer=args.diarizer, **json.loads(args.options))
    d = m.diarizer
    worst = 0.0
    for label, recording in (("two repetitions", meeting.repeat(2)), ("from 300 s on", meeting.repeat(2)[300 * rate:]),
                             ("the first 590 s", meeting[:590 * rate]), ("two repetitions again", meeting.repeat(2))):
        prepared = prepare(recording, rate, m.device)
        prepared = prepared[:prepared.numel() // 480 * 480]
        wave16 = scale_peak(resample(prepared.float(), SR, FEATURE_RATE))
        torch.cuda.synchronize()
        reference = torch.from_numpy(d._streamer().probabilities(wave16.cpu())).to(m.device)
        for call in (1, 2):
            got = d.streaming(prepared)
            difference = float((got - reference).abs().max())
            flipped = float(((got > 0.5) != (reference > 0.5)).float().mean())
            worst = max(worst, difference)
            print(f"{args.meeting} {label}, call {call}: {got.size(0) / 100:.0f} s, largest difference from the "
                  f"waveform handed over from the CPU {difference:.2e}, frames times channels that flip {flipped:.2e}",
                  flush=True)
    print(f"STREAM PROBE {'DONE' if worst < 2e-2 else 'FAILED'}: largest difference {worst:.2e}")
    sys.exit(0 if worst < 2e-2 else 1)


if __name__ == "__main__":
    main()
