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

source "$v7/verification/idle_device.sh"

for seed in "$@"; do
    [[ $seed =~ ^[0-9]+$ ]]
    order=(v6 v7)
    if (( (seed + seed / 6) % 2 )); then order=(v7 v6); fi
    for version in "${order[@]}"; do
        check_device "$gpu"
        cd "${!version}"
        run="$out/paired_${version}_$seed"
        [[ ! -e $run && ! -e $run.log ]]
        printf '%s %s %s START\n' "$(date -u +%FT%TZ)" "$PWD" "$seed"
        SEED=$seed bash "$v7/verification/run_workload.sh" dance "$run" >"$run.log" 2>&1
        printf '%s %s %s DONE\n' "$(date -u +%FT%TZ)" "$PWD" "$seed"
    done
done
