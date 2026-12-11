#!/bin/bash
# The batch calls (separate_batch / restore_batch): tests, agreement with the single calls in float32, timings
# for every speaker count, and word error rate through the batch path.
#   bash scripts/run_batch.sh [steps, default: tests check bench quality]
# Needs PY (the command that runs the environment's python: several words, so it is not quoted) and OUT.
set -uo pipefail
steps=("$@"); [[ ${#steps[@]} -gt 0 ]] || steps=(tests check bench quality)
status=0
scratch="${PBS_LOCALDIR:-${TMPDIR:-/tmp}}/mtsidon_batch_$$"
for step in "${steps[@]}"; do
    echo "$(date -Is) batch: $step"
    case "$step" in
        tests) $PY -m pytest -q --tb=short tests 2>&1 | tail -n 60 || status=1 ;;
        check) $PY tools/bench_batch.py --out "$OUT" --check || { status=1; echo "$(date -Is) check failed"; } ;;
        bench) $PY tools/bench_batch.py --out "$OUT" || { status=1; echo "$(date -Is) bench failed"; } ;;
        bench_keep)  # no graph is dropped
            $PY tools/bench_batch.py --out "$OUT" --max-graphs 100000 || { status=1; echo "$(date -Is) bench failed"; } ;;
        quality)
            for run in "fast" "batch16 --batch 16" "batch64 --batch 64"; do
                # shellcheck disable=SC2086
                $PY tools/quality.py --out "$OUT" --scratch "$scratch" --name $run \
                    || { status=1; echo "$(date -Is) quality $run failed"; }
            done
            $PY tools/quality.py --out "$OUT" --scratch "$scratch" --summarize fast batch16 batch64 || status=1
            rm -rf "$scratch" ;;
        *) echo "unknown step $step"; status=1 ;;
    esac
done
echo "$(date -Is) BATCH SCRIPT DONE (status $status)"
exit $status
