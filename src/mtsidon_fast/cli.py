"""Command line: restore every speaker of a recording into one 24 kHz file per speaker.

    mtsidon-fast meeting.wav --out out/                      # the built-in diarizer finds the speakers
    mtsidon-fast meeting.wav --out out/ --speakers 3         # a known speaker count (inputs of at most 120 s)
    mtsidon-fast meeting.wav --out out/ --rttm meeting.rttm  # the diarization is given
    mtsidon-fast meeting.wav --out out/ --activities a.npy --frame-seconds 0.01
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mtsidon-fast", description=__doc__.split("\n")[0])
    parser.add_argument("inputs", nargs="+", type=Path, help="audio files (any sample rate, mixed to mono)")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--speakers", type=int, default=None, help="known speaker count (inputs of at most 120 s)")
    parser.add_argument("--rttm", type=Path, default=None, help="given diarization: an RTTM file (one input)")
    parser.add_argument("--activities", type=Path, default=None,
                        help="given diarization: a .npy array [speakers, frames] of activities in [0, 1] (one input)")
    parser.add_argument("--frame-seconds", type=float, default=0.02, help="frame period of --activities")
    parser.add_argument("--model", default="sarulab-speech/MT-Sidon", help="release directory or Hugging Face repo")
    parser.add_argument("--diarizer", default="nvidia/Nemotron-3-Diarization", help=".nemo file, directory or repo")
    parser.add_argument("--no-refresh-cache", dest="refresh_cache", action="store_false", default=None,
                        help="use the original diarizer cache on recordings longer than 120 s")
    parser.add_argument("--exact", action="store_true",
                        help="float32 PyTorch throughout: the computation of MT-Sidon's public implementation")
    parser.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"),
                        help="precision of the conditioner pass")
    parser.add_argument("--subtype", default="PCM_16", help="soundfile subtype of the outputs")
    args = parser.parse_args(argv)
    given = args.rttm is not None or args.activities is not None
    if args.rttm is not None and args.activities is not None:
        parser.error("give --rttm or --activities, not both")
    if given and len(args.inputs) != 1:
        parser.error("a given diarization is for one input")
    if given and args.speakers:
        parser.error("--speakers is for the built-in diarizer")

    import numpy as np
    import soundfile as sf

    from . import MTSidon, read_rttm

    options = dict(dtype="float32", decoder_backend="torch", diarizer_backend="torch", graphs=False, compile=False,
                   fast_kernels=False) if args.exact else dict(dtype=args.dtype)
    model = MTSidon.from_pretrained(args.model, diarizer=args.diarizer, refresh_cache=args.refresh_cache,
                                     **options)
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.inputs:
        t0 = time.perf_counter()
        if args.rttm is not None:
            result = model.restore(path, segments=read_rttm(args.rttm))
        elif args.activities is not None:
            result = model.restore(path, activities=np.load(args.activities), frame_seconds=args.frame_seconds)
        else:
            result = model.separate(path, speakers=args.speakers)
        seconds = time.perf_counter() - t0
        files = []
        for k, (track, speaker) in enumerate(zip(result.tracks, result.speakers), 1):
            name = f"{path.stem}_speaker{k}.wav"
            sf.write(str(args.out / name), track.numpy(), result.sample_rate, subtype=args.subtype)
            files.append({"file": name, "speaker": speaker})
        duration = result.tracks.size(-1) / result.sample_rate if result.tracks.numel() else 0.0
        (args.out / f"{path.stem}.json").write_text(json.dumps(
            {"input": str(path), "tracks": files, "nobody_detected": result.nobody_detected,
             "audio_seconds": duration, "seconds": seconds}, indent=1))
        print(f"{path}: {len(files)} speaker(s), {duration:.1f} s of audio in {seconds:.2f} s")


if __name__ == "__main__":
    main()
