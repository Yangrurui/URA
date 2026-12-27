#!/usr/bin/env bash
# Each card replays the seven saved policies from its own three seeds.
set -euo pipefail
gpu=${CUDA_VISIBLE_DEVICES:?Choose one idle physical GPU}
src=$(realpath "$(dirname "$0")/..")
runs=$(realpath "${1:?Run parent}")
archive=$(realpath "${2:?Archived input weights}")
out=$(realpath "${3:?Existing output directory}")
shift 3
(( $# > 0 ))
source "$src/verification/idle_device.sh"
export PYTHONPATH="$src:/root/PartyMimic/src"
export MUJOCO_GL=disable PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset URA_FUSED_BF16 URA_CONTROL_GRAPH URA_CUDA_GRAPHS URA_VECTOR_CONTROL URA_SKIP_UNUSED_SENSORS
unset URA_FUSED_TORQUE URA_OVERLAP_SETUP URA_SMALL_STEP URA_PACK_CALIBRATION URA_PACK_QUERY URA_JOIN_HEADS
(cd "$src" && sha256sum -c --quiet verification/v8-runtime.sha256)
for seed in "$@"; do
    [[ $seed =~ ^[0-9]+$ ]]
    path="$out/seed_$seed"
    mkdir "$path"
    cd "$path"
    check_device "$gpu"
    echo "$(date -u +%FT%TZ) $gpu $seed START"
    /root/PartyMimic/.venv/bin/python -B -u "$src/verification/frozen_v8.py" "$runs" "$archive" "$seed" results.json >evaluation.log 2>&1
    echo "$(date -u +%FT%TZ) $gpu $seed DONE"
done
