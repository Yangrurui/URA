#!/usr/bin/env bash
# Usage on s92: CUDA_VISIBLE_DEVICES=... bash verification/verify.sh NEW_OUTPUT [ARCHIVE_ROOT]
set -euo pipefail
src=$(realpath "$(dirname "$0")/..")
out=$(realpath -m "${1:?Choose a new directory for verification outputs}")
archive=$(realpath "${2:-/root/URA-repro}")
export PATH="$src/../tools/bin:/root/PartyMimic/.venv/bin:$PATH"
export PYTHONPATH="$src:$src/../tools:/root/PartyMimic/src"
export MUJOCO_GL=disable PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
bash "$src/verification/properties.sh" "$out"
cd "$out"
(cd "$archive" && sha256sum -c "$src/verification/original.sha256") >integrity.log
python "$src/verification/size.py" "$archive" >size.json
python "$src/verification/signatures.py" "$archive" >signatures.json
python "$src/verification/contracts.py" "$archive" >contracts.json
python "$src/tests/audit_zoo_cpu.py" | tee zoo.log
