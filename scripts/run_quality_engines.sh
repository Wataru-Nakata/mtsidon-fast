#!/bin/bash
# Word error rate and speaker similarity of the fast configuration with cuDNN convolutions in the decoder and with
# TensorRT engines in all blocks, blocks 1-3 and blocks 2-3 (tools/quality.py).
#   bash scripts/run_quality_engines.sh [utterances, default 200]
# Needs PY and OUT, as scripts/run_quality.sh.
set -uo pipefail
n="${1:-200}"
scratch="${PBS_LOCALDIR:-${TMPDIR:-/tmp}}/mtsidon_quality_$$"
run() {  # run <name> <extra arguments...>
    echo "$(date -Is) quality: $*"
    name=$1; shift
    $PY tools/quality.py --out "$OUT" --scratch "$scratch" --utterances "$n" --name "$name" "$@" \
        || echo "$(date -Is) quality $name failed with $?"
}
run fast
run engines --options '{"decoder_options":{"engines":true}}'
run engines_1_3 --options '{"decoder_options":{"engines":true,"engine_blocks":[1,2,3]}}'
run engines_2_3 --options '{"decoder_options":{"engines":true,"engine_blocks":[2,3]}}'
$PY tools/quality.py --out "$OUT" --scratch "$scratch" --summarize fast engines engines_1_3 engines_2_3
rm -rf "$scratch"
echo "$(date -Is) QUALITY SCRIPT DONE"
