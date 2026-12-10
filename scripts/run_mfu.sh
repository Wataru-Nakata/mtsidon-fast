#!/bin/bash
# Utilization: the matrix-product ceiling of this GPU, then the fast configuration and variants of it, with the work
# and the time of every case (tools/parity.py): bash scripts/run_mfu.sh
# Needs PY, OUT and MTSIDON_FAST_REFS, as scripts/run_checks.sh.
set -uo pipefail
$PY tools/bench_matmul.py --out "$OUT" || echo "matmul bench failed"
$PY tools/parity.py --refs "$MTSIDON_FAST_REFS" --out "$OUT" --mode fast --tag fast || echo "parity fast failed"
variant() {  # variant <name> <options json>
    echo "$(date -Is) variant: $1 $2"
    $PY tools/parity.py --refs "$MTSIDON_FAST_REFS" --out "$OUT" --mode fast --tag "$1" --options "$2" \
        --cases ami3,ami30,ami120,ami300 || echo "variant $1 failed"
}
variant diarizer_float16 '{"diarizer_dtype":"float16"}'
variant decoder_trt '{"decoder_backend":"trt"}'
echo "$(date -Is) MFU SCRIPT DONE"
