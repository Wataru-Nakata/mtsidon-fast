#!/bin/bash
# What goes wrong when the conditioner drops a CUDA graph (a launch failure some calls later).
#   bash scripts/run_probe_batch.sh [variants of tools/bench_batch.py's patch_eviction, each run once in turn]
# A variant may carry prefixes: "blocking+" (CUDA_LAUNCH_BLOCKING=1: the error is raised where it happens),
# "cudnn+" (the decoder without TensorRT engines), "eager+" (no torch.compile), "plain+" (no w2v-bert-fast
# kernels). The short inputs of the batch benchmark with at most 16 graphs held, once per variant given.
# Needs PY (the command that runs the environment's python: several words, so it is not quoted) and OUT.
set -uo pipefail
variants=("$@"); [[ ${#variants[@]} -gt 0 ]] || variants=(blocking+keep_tensors keep_tensors cudnn+keep_tensors eager+keep_tensors plain+keep_tensors)
n=0
for variant in "${variants[@]}"; do
    n=$((n + 1))
    options="{}"; blocking=0; name=$variant
    while [[ $name == *+* ]]; do
        case ${name%%+*} in
            blocking) blocking=1 ;;
            cudnn) options='{"decoder_options": {"engines": false}}' ;;
            eager) options='{"compile": false}' ;;
            plain) options='{"compile": false, "fast_kernels": false}' ;;
        esac
        name=${name#*+}
    done
    echo "$(date -Is) eviction: $variant (run $n)"
    CUDA_LAUNCH_BLOCKING=$blocking $PY tools/bench_batch.py --out "$OUT/$n-$variant" --only speakers --sets short \
        --repeat 2 --max-graphs 16 --evict "$name" --options "$options" > "$OUT/evict_$n-$variant.log" 2>&1
    status=$?
    grep -c "speakers  " "$OUT/evict_$n-$variant.log" | sed "s/^/  speaker counts finished: /"
    grep -m 2 "Error\|graphs held" "$OUT/evict_$n-$variant.log" | cut -c1-200
    echo "$(date -Is) eviction: $variant (run $n) ended with status $status"
done
echo "$(date -Is) PROBE DONE"
