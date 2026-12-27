#!/usr/bin/env bash
# Run both implementations on the same free device. Alternate the order across seeds and blocks.
set -euo pipefail
gpu=${CUDA_VISIBLE_DEVICES:?Set one idle GPU index}
[[ $gpu =~ ^[0-9]+$ ]]
new=$(realpath "$(dirname "$0")/..")
old=/root/URA-repro
out=$(realpath "${1:?existing results parent}")
shift
for seed in "$@"; do
    order=(old new)
    if (( (seed + seed / 6) % 2 )); then order=(new old); fi
    for variant in "${order[@]}"; do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu")
        if (( used > 200 )); then echo "GPU $gpu is busy, skipping $variant $seed" >&2; exit 1; fi
        run="$out/block_${variant}_$seed"
        cd "${!variant}"
        echo "GPU $gpu $PWD seed $seed START $(date -u +%FT%TZ)"
        SEED=$seed bash "$new/verification/run_workload.sh" dance "$run"
        echo "GPU $gpu $PWD seed $seed DONE $(date -u +%FT%TZ)"
    done
done
