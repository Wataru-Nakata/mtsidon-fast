#!/bin/bash
# The fast configuration's parity and timing with longer decoder pieces, with and without TensorRT engines:
# bash scripts/run_step4.sh. Needs PY, OUT and MTSIDON_FAST_REFS, as scripts/run_checks.sh.
set -uo pipefail
variant() {  # variant <name> <options json>
    echo "$(date -Is) variant: $1 $2"
    $PY tools/parity.py --refs "$MTSIDON_FAST_REFS" --out "$OUT" --mode fast --tag "$1" --options "$2" \
        --cases ami3,ami30,ami120,ami300 || echo "variant $1 failed"
}
variant cudnn_750 '{}'
variant cudnn_3000 '{"decoder_options":{"chunk":3000}}'
variant engines_750 '{"decoder_options":{"engines":true}}'
variant engines_3000 '{"decoder_options":{"engines":true,"chunk":3000}}'
variant engines_1500 '{"decoder_options":{"engines":true,"chunk":1500}}'
variant engines_1_3_3000 '{"decoder_options":{"engines":true,"chunk":3000,"engine_blocks":[1,2,3]}}'
variant engines_2_3_3000 '{"decoder_options":{"engines":true,"chunk":3000,"engine_blocks":[2,3]}}'
variant engines_3000_again '{"decoder_options":{"engines":true,"chunk":3000}}'
echo "$(date -Is) STEP4 SCRIPT DONE"
