#!/bin/bash
# After a change of the fast path: the tests, the compiled conditioner's kernels by name, and the fast
# configuration's parity with the stages of every case: bash scripts/run_step2.sh
# Needs PY, OUT and MTSIDON_FAST_REFS, as scripts/run_checks.sh.
set -uo pipefail
$PY -m pytest -q --tb=short tests 2>&1 | tail -n 40
$PY tools/profile_conditioner.py --out "$OUT" --compiled --shapes 4x6000,8x1500 || echo "profile failed"
$PY tools/parity.py --refs "$MTSIDON_FAST_REFS" --out "$OUT" --mode fast --tag fast || echo "parity fast failed"
echo "$(date -Is) STEP2 SCRIPT DONE"
