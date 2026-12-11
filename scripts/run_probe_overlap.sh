#!/bin/bash
# The conditioner and the decoder at once on two streams (tools/probe_overlap.py):
# bash scripts/run_probe_overlap.sh. Needs PY, OUT and MTSIDON_FAST_REFS, as scripts/run_checks.sh.
set -uo pipefail
$PY tools/probe_overlap.py --refs "$MTSIDON_FAST_REFS" --out "$OUT" || echo "probe failed"
echo "$(date -Is) PROBE OVERLAP SCRIPT DONE"
