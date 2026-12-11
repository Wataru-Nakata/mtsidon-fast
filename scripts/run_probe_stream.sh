#!/bin/bash
# The streaming diarizer on long recordings (tools/probe_stream.py), then where each speaker is over two hours.
# Needs PY (the command that runs the environment's python: several words, so it is not quoted) and OUT.
set -uo pipefail
status=0
for meeting in ES2004a IS1009a; do
    $PY tools/probe_stream.py --meeting "$meeting" 2>&1 | grep -v "TensorRT: " | tail -n 12
    [[ ${PIPESTATUS[0]} == 0 ]] || status=1
done
$PY tools/probe_stream.py --options '{"diarizer_backend": "torch", "diarizer_dtype": "float32"}' 2>&1 | grep -v "TensorRT: " | tail -n 12
[[ ${PIPESTATUS[0]} == 0 ]] || status=1
$PY tools/probe_long.py --out "$OUT" --name default 2>&1 | grep -v "TensorRT: " | tail -n 12
$PY tools/probe_long.py --out "$OUT" --name other --meeting IS1009a 2>&1 | grep -v "TensorRT: " | tail -n 14
$PY tools/probe_long.py --out "$OUT" --name timeline --hours 0.1 --timeline 60 2>&1 | grep -v "TensorRT: " | tail -n 45
echo "$(date -Is) STREAM PROBE SCRIPT DONE (status $status)"
exit $status
