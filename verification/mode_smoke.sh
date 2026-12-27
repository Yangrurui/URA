#!/usr/bin/env bash
# Test the CLI branches using short data budgets. These are not quality benchmarks.
set -euo pipefail
out=$(realpath -m "${1:?new directory}")
mkdir "$out"
src=$PWD
cd "$out"
ckpt=/root/autodl-tmp/URA-repro-data/phase5_1a_scale30k/run_20k_to_30k/ckpt_30000.pt
while read -r mode actor estimator; do
    python -u "$src/scripts/run_ura_adapt.py" --mode "$mode" --policy_type "$actor" --estimator_mode "$estimator" \
        --suite suite_a_worn --specialist_dance dance1_subj2_peak20s --eval_suites '' \
        --budget_min 0.065 --num_rounds 2 --collect_num_envs 2 --collect_expl_noise 0.01 \
        --wm_batch_size 8 --imag_batch_size 4 --wm_steps_per_round 2 --scratch_wm_steps_per_round 2 \
        --policy_steps_per_round 2 --wav_ckpt "$ckpt" --save_dir "$out/$mode" > "$mode.log" 2>&1
    python - "$mode" <<'PY'
import json, sys, torch
from pathlib import Path
mode = sys.argv[1]
path = Path(mode)
report = json.loads((path / "adapt_report.json").read_text())
assert report["total_target_steps_used"] == 195
assert len(report["rounds"]) == 2
for r in report["rounds"]:
    assert r["wm_train"]["wm_cal_steps"] == (0 if mode == "frozen_wm" else 2)
state = torch.load(path / "adapted_policy.pt", weights_only=False, map_location="cpu")
assert all(torch.isfinite(x).all() for x in state["wav_state_dict"].values())
print(mode, "OK", report["total_target_steps_used"], "transitions")
PY
done <<'CASES'
no_value external_pm clean
scratch_wm external_pm low
frozen_wm external_pm high
ura_cross_66 ura_actor clean
ura_cross external_pm clean
ura_single external_pm low
CASES
