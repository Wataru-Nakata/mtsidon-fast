#!/bin/bash
# Utilization and what each part buys, for the README: the matrix-product ceiling, the fast configuration three
# times (separate processes), then one part changed at a time: bash scripts/run_final.sh
# Needs PY, OUT and MTSIDON_FAST_REFS, as scripts/run_checks.sh.
set -uo pipefail
$PY tools/bench_matmul.py --out "$OUT" || echo "matmul bench failed"
for i in 1 2 3; do
    $PY tools/parity.py --refs "$MTSIDON_FAST_REFS" --out "$OUT" --mode fast --tag "fast$i" || echo "parity fast$i failed"
done
variant() {  # variant <name> <options json>
    echo "$(date -Is) variant: $1 $2"
    $PY tools/parity.py --refs "$MTSIDON_FAST_REFS" --out "$OUT" --mode fast --tag "$1" --options "$2" \
        --cases ami3,ami30,ami120,ami300 || echo "variant $1 failed"
}
variant no_graphs '{"graphs":false}'
variant no_compile '{"compile":false}'
variant hf_attention '{"fast_kernels":false,"compile":false}'
variant conditioner_float32 '{"dtype":"float32"}'
variant decoder_cudnn '{"decoder_options":{"engines":false}}'
variant decoder_cudnn_750 '{"decoder_options":{"engines":false,"chunk":750}}'
variant decoder_engines_all '{"decoder_options":{"engine_blocks":[0,1,2,3]}}'
variant decoder_trt '{"decoder_backend":"trt"}'
variant decoder_torch_float16 '{"decoder_backend":"torch","decoder_dtype":"float16"}'
variant decoder_torch_float32 '{"decoder_backend":"torch"}'
variant diarizer_float32 '{"diarizer_dtype":"float32"}'
variant diarizer_torch '{"diarizer_backend":"torch","diarizer_dtype":"float32"}'
$PY tools/parity.py --refs "$MTSIDON_FAST_REFS" --out "$OUT" --mode fast --tag fast4 --cases ami3,ami30,ami120,ami300 \
    || echo "parity fast4 failed"
echo "$(date -Is) FINAL SCRIPT DONE"
