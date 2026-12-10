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
run bfloat16 --options '{"dtype":"bfloat16"}'
run float16 --options '{"dtype":"float16"}'
run float16_diarizer16 --options '{"dtype":"float16","diarizer_dtype":"float16"}'
$PY tools/quality.py --out "$OUT" --scratch "$scratch" --summarize exact bfloat16 float16 float16_diarizer16
rm -rf "$scratch"
echo "$(date -Is) QUALITY SCRIPT DONE"
