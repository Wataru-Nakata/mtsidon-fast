#!/bin/bash
# A recording of several hours (an AMI meeting repeated): does a diarizer channel keep its speaker?
#   bash scripts/run_probe_long.sh [timeline]
# Without an argument: two hours with the default diarizer (TensorRT, float16), with the PyTorch diarizer in
# float32, on another meeting, and half an hour. With "timeline": two repetitions of two meetings, each
# channel's speech every 60 s next to the offline pass on the same 60 s.
# Needs PY (the command that runs the environment's python: several words, so it is not quoted) and OUT.
set -uo pipefail
if [[ "${1:-}" == timeline ]]; then
    for meeting in ES2004a IS1009a; do
        $PY tools/probe_long.py --out "$OUT" --name "timeline_$meeting" --meeting "$meeting" --hours 0.1 \
            --timeline 60 2>&1 | grep -v "TensorRT: " | tail -n 60
    done
else
    $PY tools/probe_long.py --out "$OUT" --name default 2>&1 | grep -v "TensorRT: " | tail -n 12
    $PY tools/probe_long.py --out "$OUT" --name torch --options '{"diarizer_backend": "torch", "diarizer_dtype": "float32"}' 2>&1 | grep -v "TensorRT: " | tail -n 12
    $PY tools/probe_long.py --out "$OUT" --name other --meeting IS1009a 2>&1 | grep -v "TensorRT: " | tail -n 12
    $PY tools/probe_long.py --out "$OUT" --name short --hours 0.5 2>&1 | grep -v "TensorRT: " | tail -n 8
fi
echo "$(date -Is) LONG PROBE DONE"
