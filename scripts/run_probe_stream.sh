#!/bin/bash
# The streaming diarizer on a long recording, with features in pieces and in one call (tools/probe_stream.py).
# Needs PY (the command that runs the environment's python: several words, so it is not quoted) and OUT.
set -uo pipefail
for meeting in ES2004a IS1009a; do
    $PY tools/probe_stream.py --meeting "$meeting" 2>&1 | grep -v "TensorRT: " | tail -n 45
done
echo "$(date -Is) STREAM PROBE SCRIPT DONE"
