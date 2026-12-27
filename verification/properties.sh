#!/usr/bin/env bash
# No robot assets needed. Use the current Python with verification/requirements.txt installed.
set -euo pipefail
src=$(realpath "$(dirname "$0")/..")
out=$(realpath -m "${1:?Choose a new output directory}")
mkdir "$out"
export PYTHONPATH="$src${PYTHONPATH:+:$PYTHONPATH}" MUJOCO_GL=disable PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
export HYPOTHESIS_STORAGE_DIRECTORY="$out/.hypothesis"
cd "$out"
python "$src/verification/prove_invariants.py" proofs.json
python "$src/verification/mutations.py" mutations.json
python -m pytest -p no:cacheprovider -q "$src"/tests/test_*.py --hypothesis-show-statistics --tb=short | tee properties.log
