#!/bin/bash
# Word error rate and speaker similarity of the exact configuration and of faster ones (tools/quality.py).
#   bash scripts/run_quality.sh [utterances, default 200]
# Needs PY (the command that runs the environment's python: several words, so it is not quoted) and OUT.
set -uo pipefail
n="${1:-200}"
scratch="${PBS_LOCALDIR:-${TMPDIR:-/tmp}}/mtsidon_quality_$$"
run() {  # run <name> <extra arguments...>
    echo "$(date -Is) quality: $*"
    name=$1; shift
    $PY tools/quality.py --out "$OUT" --scratch "$scratch" --utterances "$n" --name "$name" "$@" \
        || echo "$(date -Is) quality $name failed with $?"
}
run exact --exact
run fast
run decoder_cudnn --options '{"decoder_options":{"engines":false}}'
run decoder_engines_all --options '{"decoder_options":{"engine_blocks":[0,1,2,3]}}'
run decoder_trt --options '{"decoder_backend":"trt"}'
run bfloat16 --options '{"dtype":"bfloat16"}'
run diarizer_float32 --options '{"diarizer_dtype":"float32"}'
$PY tools/quality.py --out "$OUT" --scratch "$scratch" --summarize exact fast decoder_cudnn decoder_engines_all \
    decoder_trt bfloat16 diarizer_float32
rm -rf "$scratch"
echo "$(date -Is) QUALITY SCRIPT DONE"
