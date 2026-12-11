#!/bin/bash
# The batch calls (separate_batch / restore_batch): tests, agreement with the single calls in float32, timings
# for every speaker count, and word error rate through the batch path.
#   bash scripts/run_batch.sh [steps, default: tests check bench quality; also long, stress, bench_keep, corpus]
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
        long) $PY tools/probe_long.py --out "$OUT" || { status=1; echo "$(date -Is) long failed"; } ;;
        stress)  # few graphs held, so that many are retired
            for i in 1 2; do
                $PY tools/bench_batch.py --out "$OUT/stress$i" --only speakers,mixed --repeat 2 --max-graphs 16 \
                    > "$OUT/stress$i.log" 2>&1 || { status=1; echo "$(date -Is) stress $i failed"; }
                grep "Error\|graphs held\|BENCH DONE" "$OUT/stress$i.log" | cut -c1-200
            done ;;
        quality)
            for run in "fast" "batch16 --batch 16" "batch64 --batch 64"; do
                # shellcheck disable=SC2086
                $PY tools/quality.py --out "$OUT" --scratch "$scratch" --name $run \
                    || { status=1; echo "$(date -Is) quality $run failed"; }
            done
            $PY tools/quality.py --out "$OUT" --scratch "$scratch" --summarize fast batch16 batch64 || status=1
            rm -rf "$scratch" ;;
        corpus)  # a corpus in its order: the cost before shapes have repeated
            # the first run is thrown away: a run's first segment depends on its place in the job
            for run in "warm --batch 16 --utterances 200" "batch16 --batch 16" "batch16_c1 --batch 16 --capture-after 1" \
                       "batch16_c4 --batch 16 --capture-after 4" "batch64 --batch 64" \
                       "batch64_c1 --batch 64 --capture-after 1" "batch16_stages --batch 16 --stages" \
                       "sorted16 --batch 16 --sort" "sorted16_c1 --batch 16 --sort --capture-after 1" \
                       "sorted64 --batch 64 --sort" "single" "sorted_single --sort"; do
                # shellcheck disable=SC2086
                $PY tools/bench_corpus.py --out "$OUT" --name $run 2>&1 | grep "^{\|CORPUS DONE\|Error" | cut -c1-600 \
                    || { status=1; echo "$(date -Is) corpus $run failed"; }
            done ;;
        *) echo "unknown step $step"; status=1 ;;
    esac
done
echo "$(date -Is) BATCH SCRIPT DONE (status $status)"
exit $status
