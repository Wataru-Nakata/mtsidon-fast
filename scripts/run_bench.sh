#!/bin/bash
# What each part of the fast configuration buys: the decoder's backends, then the pipeline with one part changed.
#   bash scripts/run_bench.sh [cases, default ami3,ami30,ami120]
# Needs PY (the command that runs the environment's python: several words, so it is not quoted), OUT and
# MTSIDON_FAST_REFS, as scripts/run_checks.sh.
set -uo pipefail
cases="${1:-ami3,ami30,ami120}"
echo "$(date -Is) decoder backends"
$PY tools/bench_decoder.py --out "$OUT" || echo "$(date -Is) decoder bench failed with $?"
run() {  # run <tag> <options JSON>
    echo "$(date -Is) variant: $1 $2"
    $PY tools/parity.py --refs "$MTSIDON_FAST_REFS" --out "$OUT" --mode fast --tag "$1" --options "$2" --cases "$cases" \
        || echo "$(date -Is) variant $1 failed with $?"
}
run fast '{}'
run no_graphs '{"graphs":false}'
run no_compile '{"compile":false}'
run hf_attention '{"fast_kernels":false,"compile":false}'
run conditioner_float32 '{"dtype":"float32"}'
run conditioner_bfloat16 '{"dtype":"bfloat16"}'
run decoder_fused '{"decoder_backend":"fused"}'
run decoder_torch_float16 '{"decoder_backend":"torch","decoder_dtype":"float16"}'
run decoder_torch_float32 '{"decoder_backend":"torch"}'
run diarizer_float16 '{"diarizer_dtype":"float16"}'
run diarizer_torch '{"diarizer_backend":"torch"}'
echo "$(date -Is) BENCH DONE"
