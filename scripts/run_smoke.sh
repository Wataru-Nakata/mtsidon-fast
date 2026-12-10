#!/bin/bash
# The user-facing paths on a GPU (tools/smoke.py), the Hub download included: bash scripts/run_smoke.sh
# Needs PY (the command that runs the environment's python) and OUT (output directory).
set -euo pipefail
scratch="${TMPDIR:-/tmp}/smoke"
mkdir -p "$scratch"
HF_HUB_OFFLINE=0 HF_HOME="$scratch/hf" $PY tools/smoke.py --out "$OUT" --scratch "$scratch"
