#!/usr/bin/env bash
# Run from a v7 checkout. Pass one idle physical GPU and one or more seeds.
set -euo pipefail
gpu=${CUDA_VISIBLE_DEVICES:?Choose one idle GPU index}
[[ $gpu =~ ^[0-9]+$ ]]
v7=$(realpath "$(dirname "$0")/..")
v6=$(realpath "${1:?Path to the v6 checkout}")
out=$(realpath "${2:?Existing output parent}")
shift 2
(( $# > 0 ))
unset URA_TAPE_MODE URA_OPERATOR_PROFILE URA_PHYSICS_PROFILE
unset URA_FUSED_BF16 URA_CONTROL_GRAPH URA_CUDA_GRAPHS URA_VECTOR_CONTROL
unset URA_SKIP_UNUSED_SENSORS URA_FUSED_TORQUE

check_device() {
    local mem util apps
    IFS=, read -r mem util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
    apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
    printf '%s GPU %s used %s MiB util %s%%\n' "$(date -u +%FT%TZ)" "$gpu" "$mem" "$util"
    free -h | head -2
    cat /sys/fs/cgroup/memory.{current,max}
    if [[ -n $apps ]] || (( mem > 120 || util > 5 )); then
        echo "GPU $gpu is busy" >&2
        return 1
    fi
}

for seed in "$@"; do
    [[ $seed =~ ^[0-9]+$ ]]
    order=(v6 v7)
    if (( (seed + seed / 6) % 2 )); then order=(v7 v6); fi
    for version in "${order[@]}"; do
        check_device
        cd "${!version}"
        run="$out/paired_${version}_$seed"
        [[ ! -e $run && ! -e $run.log ]]
        printf '%s %s %s START\n' "$(date -u +%FT%TZ)" "$PWD" "$seed"
        SEED=$seed bash "$v7/verification/run_workload.sh" dance "$run" >"$run.log" 2>&1
        printf '%s %s %s DONE\n' "$(date -u +%FT%TZ)" "$PWD" "$seed"
    done
done
