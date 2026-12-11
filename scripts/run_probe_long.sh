#!/bin/bash
# A recording of several hours (an AMI meeting repeated): does a diarizer channel keep its speaker?
# With the default diarizer (TensorRT, float16), with the PyTorch diarizer in float32, and on another meeting.
# Needs PY (the command that runs the environment's python: several words, so it is not quoted) and OUT.
set -uo pipefail
$PY tools/probe_long.py --out "$OUT" --name default 2>&1 | grep -v "TensorRT: " | tail -n 12
$PY tools/probe_long.py --out "$OUT" --name torch --options '{"diarizer_backend": "torch", "diarizer_dtype": "float32"}' 2>&1 | grep -v "TensorRT: " | tail -n 12
$PY tools/probe_long.py --out "$OUT" --name other --meeting IS1009a 2>&1 | grep -v "TensorRT: " | tail -n 12
$PY tools/probe_long.py --out "$OUT" --name short --hours 0.5 2>&1 | grep -v "TensorRT: " | tail -n 8
echo "$(date -Is) LONG PROBE DONE"
