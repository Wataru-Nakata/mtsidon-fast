#!/bin/bash
# What goes wrong when the conditioner drops a CUDA graph (a launch failure some calls later).
#   bash scripts/run_probe_batch.sh [variants of tools/bench_batch.py's patch_eviction, each run once in turn]
# First tools/probe_graph_pool.py (graphs sharing a pool, one destroyed), then the short inputs of the batch
# benchmark with at most 16 graphs held, once per variant given.
# Needs PY (the command that runs the environment's python: several words, so it is not quoted) and OUT.
set -uo pipefail
variants=("$@"); [[ ${#variants[@]} -gt 0 ]] || variants=(keep_graph keep_graph keep_graph keep_graph drop drop drop)
$PY tools/probe_graph_pool.py 2>&1 | tail -n 30
n=0
for variant in "${variants[@]}"; do
    n=$((n + 1))
    echo "$(date -Is) eviction: $variant (run $n)"
    $PY tools/bench_batch.py --out "$OUT/$n-$variant" --only speakers --sets short --repeat 2 --max-graphs 16 \
        --evict "$variant" > "$OUT/evict_$n-$variant.log" 2>&1
    status=$?
    grep -c "speakers  " "$OUT/evict_$n-$variant.log" | sed "s/^/  speaker counts finished: /"
    grep -m 2 "Error\|graphs held" "$OUT/evict_$n-$variant.log" | cut -c1-200
    echo "$(date -Is) eviction: $variant (run $n) ended with status $status"
done
echo "$(date -Is) PROBE DONE"
