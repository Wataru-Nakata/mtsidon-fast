#!/bin/bash
# What goes wrong when the conditioner drops a CUDA graph (a launch failure some calls later): the short inputs
# of the batch benchmark with at most 16 graphs held, once per variant of tools/bench_batch.py's patch_eviction.
# Needs PY (the command that runs the environment's python: several words, so it is not quoted) and OUT.
set -uo pipefail
for variant in drop graveyard keep_tensors keep_graph sync no_empty_cache drop; do
    echo "$(date -Is) eviction: $variant"
    $PY tools/bench_batch.py --out "$OUT/$variant" --only speakers --sets short --repeat 2 --max-graphs 16 \
        --evict "$variant" > "$OUT/evict_$variant.log" 2>&1
    status=$?
    grep -c "speakers  " "$OUT/evict_$variant.log" | sed "s/^/  speaker counts finished: /"
    grep -m 3 "Error\|graphs held" "$OUT/evict_$variant.log" | cut -c1-200
    echo "$(date -Is) eviction: $variant ended with status $status"
done
echo "$(date -Is) PROBE DONE"
