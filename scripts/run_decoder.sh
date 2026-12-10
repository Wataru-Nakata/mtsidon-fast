#!/bin/bash
# The decoder's backends, and the fast configuration on shapes that a replayed graph pads.
#   bash scripts/run_decoder.sh
# Needs PY, OUT and MTSIDON_FAST_REFS, as scripts/run_checks.sh.
set -uo pipefail
$PY -m pytest -q tests 2>&1 | tail -n 25
echo "$(date -Is) decoder backends"
$PY tools/bench_decoder.py --out "$OUT" || echo "$(date -Is) decoder bench failed with $?"
run() {  # run <tag> <options JSON> [cases]
    echo "$(date -Is) variant: $1 $2 ${3:-all}"
    $PY tools/parity.py --refs "$MTSIDON_FAST_REFS" --out "$OUT" --mode fast --tag "$1" --options "$2" ${3:+--cases "$3"} \
        || echo "$(date -Is) variant $1 failed with $?"
}
run padded_float32 '{"dtype":"float32","decoder_backend":"torch"}' libri,ami7,ami30_k6,ami3
run fused '{"decoder_backend":"fused"}'
run diarizer_float16 '{"diarizer_dtype":"float16"}'
echo "$(date -Is) DECODER SCRIPT DONE"
