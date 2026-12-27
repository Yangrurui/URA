#!/usr/bin/env bash
# One pair per device and diagnostic. Use a different directory for new receipts.
set -euo pipefail
gpu=${CUDA_VISIBLE_DEVICES:?Choose one idle physical GPU}
v8=$(realpath "$(dirname "$0")/..")
v7=$(realpath "${1:?Frozen checkout}")
out=$(realpath "${2:?Existing output directory}")
seed=${3:?Seed}
shift 3
source "$v8/verification/idle_device.sh"
[[ $gpu =~ ^[0-9]+$ && $seed =~ ^[0-9]+$ ]]
unset URA_TAPE_MODE URA_OPERATOR_PROFILE URA_PHYSICS_PROFILE URA_SOLVER_PROFILE
unset URA_FUSED_BF16 URA_CONTROL_GRAPH URA_CUDA_GRAPHS URA_VECTOR_CONTROL URA_SKIP_UNUSED_SENSORS
unset URA_FUSED_TORQUE URA_OVERLAP_SETUP URA_SMALL_STEP URA_PACK_CALIBRATION URA_PACK_QUERY URA_JOIN_HEADS
for kind in "$@"; do
    case $kind in
        physics) mode=URA_PHYSICS_PROFILE=1 ;;
        stage) mode=URA_TAPE_MODE=profile ;;
        solver) mode=URA_SOLVER_PROFILE=1 ;;
        graph) mode=URA_OPERATOR_PROFILE=graph ;;
        *) exit 2 ;;
    esac
    order=(v7 v8)
    if (( (gpu + seed / 6) % 2 )); then order=(v8 v7); fi
    for version in "${order[@]}"; do
        cd "${!version}"
        sha256sum -c --quiet "verification/$version-runtime.sha256"
        run="$out/${kind}_${version}_$seed"
        [[ ! -e $run && ! -e $run.log ]]
        check_device "$gpu"
        echo "$(date -u +%FT%TZ) $kind $version $gpu $seed START"
        env "$mode" SEED="$seed" bash "$v8/verification/run_workload.sh" dance "$run" >"$run.log" 2>&1
        echo "$(date -u +%FT%TZ) $kind $version $gpu $seed DONE"
    done
done
