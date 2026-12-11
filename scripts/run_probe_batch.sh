#!/bin/bash
# Where a failure in the batch benchmark comes from: the short inputs with every kernel launch blocking (the
# error is then raised by the operation that caused it), then the whole benchmark without graph eviction.
# Needs PY (the command that runs the environment's python: several words, so it is not quoted) and OUT.
set -uo pipefail
echo "$(date -Is) blocking launches"
CUDA_LAUNCH_BLOCKING=1 $PY tools/bench_batch.py --out "$OUT/blocking" --only speakers --sets short --repeat 1 2>&1 \
    | grep -v "TensorRT: " | tail -n 60
echo "$(date -Is) no eviction"
$PY tools/bench_batch.py --out "$OUT" --only speakers,mixed,detect --max-graphs 100000 2>&1 | grep -v "TensorRT: " | tail -n 80
echo "$(date -Is) PROBE DONE"
