#!/bin/bash
# The decoder's variants: the tests, whole decodes (tools/probe_fused.py), then the fast configuration's parity
# with cuDNN convolutions and with TensorRT engines in all blocks, blocks 1-3 and blocks 2-3:
# bash scripts/run_step3.sh. Needs PY, OUT and MTSIDON_FAST_REFS, as scripts/run_checks.sh.
set -uo pipefail
$PY -m pytest -q --tb=short tests 2>&1 | tail -n 40
$PY tools/probe_fused.py --out "$OUT" || echo "probe failed"
variant() {  # variant <name> <options json> [cases]
    echo "$(date -Is) variant: $1 $2"
    $PY tools/parity.py --refs "$MTSIDON_FAST_REFS" --out "$OUT" --mode fast --tag "$1" --options "$2" \
        --cases "${3:-ami3,ami30,ami120,ami300}" || echo "variant $1 failed"
}
$PY tools/parity.py --refs "$MTSIDON_FAST_REFS" --out "$OUT" --mode fast --tag fast || echo "parity fast failed"
variant engines '{"decoder_options":{"engines":true}}'
variant engines_1_3 '{"decoder_options":{"engines":true,"engine_blocks":[1,2,3]}}'
variant engines_2_3 '{"decoder_options":{"engines":true,"engine_blocks":[2,3]}}'
echo "$(date -Is) STEP3 SCRIPT DONE"
