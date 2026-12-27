#!/usr/bin/env bash
# Use the same card for both implementations and counterbalance order across two invocations.
set -euo pipefail
candidate=$(realpath "$(dirname "$0")/..")
archive=/root/URA-repro
gpu=${CUDA_VISIBLE_DEVICES:?Set one idle GPU index}
check=${1:?aged or n1}
count=${2:?repeats}
first=${3:?archive or candidate}
out=$(realpath "${4:?existing output directory}")
[[ $gpu =~ ^[0-9]+$ && $check =~ ^(aged|n1)$ && $count =~ ^[1-9][0-9]*$ && $first =~ ^(archive|candidate)$ ]]
order=(archive candidate)
if [[ $first == candidate ]]; then order=(candidate archive); fi
cd "$out"
for version in "${order[@]}"; do
    path="release_v2_${check}_${version}_$gpu.json"
    if [[ ${URA_REPEAT_SUITE:-} == held_out ]]; then path="release_v4_holdout_${version}_$gpu.json"; fi
    [[ ! -e $path ]]
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu")
    if (( used > 200 )); then echo "GPU $gpu busy, stopping" >&2; exit 1; fi
    echo "$check on GPU $gpu: $version at $(date -u +%FT%TZ)"
    PYTHONPATH="${!version}:/root/PartyMimic/src" python -u "$candidate/verification/check_$check.py" "$path" --repeats "$count"
done
