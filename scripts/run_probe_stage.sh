#!/bin/bash
# A stage alone, after the other stage and inside a call (tools/probe_stage.py):
# bash scripts/run_probe_stage.sh. Needs PY, OUT and MTSIDON_FAST_REFS, as scripts/run_checks.sh.
set -uo pipefail
$PY tools/probe_stage.py --refs "$MTSIDON_FAST_REFS" --out "$OUT" || echo "probe failed"
echo "$(date -Is) PROBE STAGE SCRIPT DONE"
