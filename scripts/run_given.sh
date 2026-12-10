#!/bin/bash
# restore() with a given diarization against separate(): word error rate and similarity (tools/quality.py --given).
#   bash scripts/run_given.sh [utterances, default 200]
# Needs PY (the command that runs the environment's python) and OUT.
set -uo pipefail
n="${1:-200}"
scratch="${PBS_LOCALDIR:-${TMPDIR:-/tmp}}/mtsidon_given_$$"
for spec in "fast" "given_soft --given soft" "given_binary --given binary"; do
    read -r name extra <<< "$spec"
    echo "$(date -Is) quality: $spec"
    # shellcheck disable=SC2086
    $PY tools/quality.py --out "$OUT" --scratch "$scratch" --utterances "$n" --name "$name" $extra \
        || echo "$(date -Is) quality $name failed with $?"
done
$PY tools/quality.py --out "$OUT" --scratch "$scratch" --summarize fast given_soft given_binary
rm -rf "$scratch"
echo "$(date -Is) QUALITY SCRIPT DONE"
