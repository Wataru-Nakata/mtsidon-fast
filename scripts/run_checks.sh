#!/bin/bash
# Parity with the reference dumps, then the fast configuration: bash scripts/run_checks.sh [exact] [fast]
# Needs PY (the command that runs the environment's python: several words, so it is not quoted), OUT (output directory) and MTSIDON_FAST_REFS (the dumps).
set -euo pipefail
modes=("$@"); [[ ${#modes[@]} -gt 0 ]] || modes=(exact fast)
status=0
$PY -m pytest -q --tb=short tests 2>&1 | tail -n 60 || status=1
for mode in "${modes[@]}"; do
    echo "$(date -Is) parity: $mode"
    $PY tools/parity.py --refs "$MTSIDON_FAST_REFS" --out "$OUT" --mode "$mode" || { status=$?; echo "$(date -Is) parity $mode failed with $status"; }
done
exit $status
