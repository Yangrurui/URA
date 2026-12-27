#!/usr/bin/env bash
# Keep both versions on the same physical card and alternate the launch order.
set -euo pipefail
gpu=${CUDA_VISIBLE_DEVICES:?Choose one idle physical GPU}
[[ $gpu =~ ^[0-9]+$ ]]
v8=$(realpath "$(dirname "$0")/..")
v7=$(realpath "${1:?Path to the frozen v7 checkout}")
out=$(realpath "${2:?Existing output parent}")
shift 2
(( $# > 0 ))
unset URA_TAPE_MODE URA_OPERATOR_PROFILE URA_PHYSICS_PROFILE URA_SOLVER_PROFILE
unset URA_FUSED_BF16 URA_CONTROL_GRAPH URA_CUDA_GRAPHS URA_VECTOR_CONTROL URA_SKIP_UNUSED_SENSORS
unset URA_FUSED_TORQUE URA_OVERLAP_SETUP URA_SMALL_STEP URA_PACK_CALIBRATION URA_PACK_QUERY URA_JOIN_HEADS
source "$v8/verification/idle_device.sh"
for seed in "$@"; do
    [[ $seed =~ ^[0-9]+$ ]]
    order=(v7 v8)
    if (( (seed + seed / 6) % 2 )); then order=(v8 v7); fi
    for version in "${order[@]}"; do
        cd "${!version}"
        sha256sum -c --quiet "verification/$version-runtime.sha256"
        run="$out/paired_${version}_$seed"
        [[ ! -e $run && ! -e $run.log ]]
        check_device "$gpu"
        printf '%s %s %s %s START\n' "$(date -u +%FT%TZ)" "$version" "$gpu" "$seed"
        SEED=$seed bash "$v8/verification/run_workload.sh" dance "$run" >"$run.log" 2>&1
        [[ -s $run/adapt_report.json && -s $run/adapted_policy.pt ]]
        if [[ $version == v8 ]]; then
            grep -q 'Module ura.bench._spatial' "$run.log"
            if grep -qE 'Small-world kernels unavailable|NVRTC unavailable' "$run.log"; then exit 1; fi
        fi
        printf '%s %s %s %s DONE\n' "$(date -u +%FT%TZ)" "$version" "$gpu" "$seed"
    done
done
