#!/usr/bin/env bash
# Independent four-arm block. Each seed stays on one card across all arms.
set -euo pipefail
gpu=${CUDA_VISIBLE_DEVICES:?Choose one idle physical GPU}
v8=$(realpath "$(dirname "$0")/..")
v7=$(realpath "${1:?Path to v7}")
original=$(realpath "${2:?Path to original}")
out=$(realpath "${3:?Existing new output parent}")
stock=$v8
shift 3
(( $# > 0 ))
[[ $gpu =~ ^[0-9]+$ ]]
source "$v8/verification/idle_device.sh"
unset URA_TAPE_MODE URA_OPERATOR_PROFILE URA_PHYSICS_PROFILE URA_SOLVER_PROFILE
unset URA_FUSED_BF16 URA_CONTROL_GRAPH URA_CUDA_GRAPHS URA_VECTOR_CONTROL URA_SKIP_UNUSED_SENSORS
unset URA_FUSED_TORQUE URA_OVERLAP_SETUP URA_SMALL_STEP URA_PACK_CALIBRATION URA_PACK_QUERY URA_JOIN_HEADS
# Williams design, plus a reverse pair to balance each pair of arms at N=18.
orders=("original v7 v8 stock" "v7 stock original v8" "stock v8 v7 original" "v8 original stock v7")
for seed in "$@"; do
    [[ $seed =~ ^[0-9]+$ ]] && (( seed >= 42 && seed < 60 )) || exit 2
    index=$(( (seed - 42) % 4 ))
    if (( seed == 59 )); then index=2; fi
    read -ra order <<<"${orders[index]}"
    for version in "${order[@]}"; do
        cd "${!version}"
        enabled=1
        case "$version" in
            original) manifest="$v8/verification/original.sha256" ;;
            stock) manifest=verification/v8-runtime.sha256; enabled=0 ;;
            *) manifest="verification/$version-runtime.sha256" ;;
        esac
        sha256sum -c --quiet "$manifest"
        run="$out/${version}_$seed"
        [[ ! -e $run && ! -e $run.log ]]
        check_device "$gpu"
        echo "$(date -u +%FT%TZ) $version $gpu $seed START"
        URA_SMALL_STEP="$enabled" SEED="$seed" bash "$v8/verification/run_workload.sh" dance "$run" >"$run.log" 2>&1
        [[ -s $run/adapt_report.json && -s $run/adapted_policy.pt ]]
        if [[ $version == v8 ]]; then
            grep -q 'Module ura.bench._spatial' "$run.log"
            if grep -qE 'Small-world kernels unavailable|NVRTC unavailable' "$run.log"; then exit 1; fi
        fi
        echo "$(date -u +%FT%TZ) $version $gpu $seed DONE"
    done
done
