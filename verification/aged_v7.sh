#!/usr/bin/env bash
# Run the same archived dance checkpoint in each checkout. Use the six permutations once each.
set -euo pipefail
gpu=${CUDA_VISIBLE_DEVICES:?Choose one idle physical GPU index}
v7=$(realpath "$(dirname "$0")/..")
original=$(realpath "${1:?Path to the original code}")
v6=$(realpath "${2:?Path to the v6 code}")
out=$(realpath -m "${3:?New output directory}")
design=${4:?Order index, 0 through 5}
repeats=${5:-4}
[[ $design =~ ^[0-5]$ && $repeats =~ ^[1-9][0-9]*$ ]]
orders=("original v6 v7" "v6 v7 original" "v7 original v6" "v7 v6 original" "v6 original v7" "original v7 v6")
read -ra versions <<<"${orders[design]}"
source "$v7/verification/idle_device.sh"
unset URA_REPEAT_SUITE URA_FUSED_BF16 URA_CONTROL_GRAPH URA_CUDA_GRAPHS
unset URA_VECTOR_CONTROL URA_SKIP_UNUSED_SENSORS URA_FUSED_TORQUE
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=disable OMP_NUM_THREADS=2
mkdir "$out"
cd "$out"
for version in "${versions[@]}"; do
    check_device "$gpu"
    printf '%s %s %s START\n' "$(date -u +%FT%TZ)" "$version" "$gpu" | tee -a order.log
    PYTHONPATH="${!version}:/root/PartyMimic/src" /root/PartyMimic/.venv/bin/python -u \
        "$v7/verification/check_aged.py" "$version.json" --repeats "$repeats" > "$version.log" 2>&1
    printf '%s %s %s DONE\n' "$(date -u +%FT%TZ)" "$version" "$gpu" | tee -a order.log
done
