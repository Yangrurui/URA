#!/usr/bin/env bash
# Usage: CUDA_VISIBLE_DEVICES=5 bash verification/benchmarks.sh NEW_OUTPUT [N1_REPLAY]
set -euo pipefail
src=$(realpath "$(dirname "$0")/..")
archive=/root/URA-repro
checks=$src/verification
out=$(realpath -m "${1:?Choose a new directory}")
mkdir "$out"
tape=$(realpath -m "${2:-$out/n1.pt}")
export PATH="/root/PartyMimic/.venv/bin:$PATH" MUJOCO_GL=disable PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
cd "$out"
for label in before after; do
    tree=$src
    ref=after_ref
    if [[ $label == before ]]; then
        tree=$archive
        ref=original_ref
    fi
    export PYTHONPATH="$tree:/root/PartyMimic/src"
    python "$checks/benchmark.py" "$tape" "$label.json" --fixed-window fixed.pt
    python "$checks/reference_benchmark.py" "$ref.json"
    python "$checks/profile_step.py" "${label}_step.json"
done
python "$checks/bench_gae.py" "$archive" gae.json
sha256sum "$tape" fixed.pt >inputs.sha256
python - "$checks" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from compare_artifacts import benchmark_errors
errors = benchmark_errors(*map(Path, ["before.pt", "after.pt", "original_ref.pt", "after_ref.pt"]))
Path("errors.json").write_text(json.dumps(errors, indent=2) + "\n")
PY
