"""The inputs of the parity checks and benchmarks: windows of public recordings.

MTSIDON_FAST_AMI: a directory with AMI's <meeting>.Mix-Headset.wav files (16 kHz, CC BY 4.0).
MTSIDON_FAST_LIBRISPEECH: LibriSpeech's test-clean directory (the one holding the speaker directories).

A case: name, file, start and duration in seconds (None: the whole file), mode ("detect": the speakers the
diarizer finds; an integer: that many speakers known; "given": activities given, taken from the reference's
diarizer) and, optionally, rate: the input is resampled to that rate first, to exercise other input rates.
"""

import os
from pathlib import Path


def cases(which: str = "all") -> list[dict]:
    ami = Path(os.environ["MTSIDON_FAST_AMI"])
    libri = Path(os.environ["MTSIDON_FAST_LIBRISPEECH"])
    meeting = ami / "ES2004a.Mix-Headset.wav"
    other = ami / "IS1009a.Mix-Headset.wav"
    utterance = sorted(libri.glob("*/*/*.flac"))[0]
    out = [
        {"name": "libri", "path": utterance, "start": 0.0, "dur": None, "mode": "detect"},
        {"name": "ami3", "path": meeting, "start": 300.0, "dur": 3.0, "mode": "detect"},
        {"name": "ami7", "path": meeting, "start": 420.0, "dur": 7.31, "mode": "detect"},
        {"name": "ami10", "path": meeting, "start": 300.0, "dur": 10.0, "mode": "detect"},
        {"name": "ami30", "path": meeting, "start": 300.0, "dur": 30.0, "mode": "detect"},
        {"name": "ami30_44k", "path": meeting, "start": 300.0, "dur": 30.0, "mode": "detect", "rate": 44100},
        {"name": "ami30_k2", "path": meeting, "start": 300.0, "dur": 30.0, "mode": 2},
        {"name": "ami30_k6", "path": meeting, "start": 300.0, "dur": 30.0, "mode": 6},
        {"name": "ami30_given", "path": other, "start": 200.0, "dur": 30.0, "mode": "given"},
        {"name": "ami60", "path": other, "start": 200.0, "dur": 60.0, "mode": "detect"},
        {"name": "ami120", "path": meeting, "start": 300.0, "dur": 120.0, "mode": "detect"},
        {"name": "ami300", "path": meeting, "start": 200.0, "dur": 300.5, "mode": "detect"},
    ]
    # every speaker count, at 10 s and at 30 s
    out += [{"name": f"ami10_k{k}", "path": meeting, "start": 300.0, "dur": 10.0, "mode": k} for k in range(1, 9)]
    out += [{"name": f"ami30_k{k}", "path": meeting, "start": 300.0, "dur": 30.0, "mode": k} for k in (1, 3, 4, 5, 7, 8)]
    if which == "all":
        return out
    if which == "speakers":
        return [case for case in out if "_k" in case["name"] and case["name"] not in ("ami30_k2", "ami30_k6")]
    names = set(which.split(","))
    return [case for case in out if case["name"] in names]
