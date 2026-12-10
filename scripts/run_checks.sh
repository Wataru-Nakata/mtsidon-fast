#!/bin/bash
# Parity with the reference dumps, then the fast configuration: bash scripts/run_checks.sh [exact] [fast]
# Needs PY (the environment's python), OUT (output directory) and MTSIDON_FAST_REFS (the dumps).
set -euo pipefail
modes=("$@"); [[ ${#modes[@]} -gt 0 ]] || modes=(exact fast)
status=0
for mode in "${modes[@]}"; do
    echo "$(date -Is) parity: $mode"
    "$PY" tools/parity.py --refs "$MTSIDON_FAST_REFS" --out "$OUT" --mode "$mode" || { status=$?; echo "$(date -Is) parity $mode failed with $status"; }
done
exit $status
