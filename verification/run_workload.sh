#!/usr/bin/env bash
# Usage from either source tree: bash path/to/run_workload.sh {dance,train,ddp,rotate} /empty/out
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MUJOCO_GL=disable
py=/root/PartyMimic/.venv/bin/python
data=/root/autodl-tmp/URA-repro-data/phase5_1a_scale30k
ckpt=$data/run_20k_to_30k/ckpt_30000.pt
out=$(realpath -m "$2")
mkdir "$out"
src=$PWD
checks=$(dirname "$(realpath "$0")")
export PYTHONPATH="$src:/root/PartyMimic/src"
cd "$out"
case "$1" in
    dance)
        entry="$src/scripts/run_ura_adapt.py"
        if [[ -n ${URA_SOLVER_PROFILE:-} ]]; then
            entry="$checks/profile_solver.py"
        elif [[ -n ${URA_OPERATOR_PROFILE:-} ]]; then
            entry="$checks/profile_operators.py"
        elif [[ -n ${URA_PHYSICS_PROFILE:-} ]]; then
            entry="$checks/profile_physics.py"
        elif [[ -n ${URA_TAPE_MODE:-} ]]; then
            entry="$checks/round_tape.py"
        fi
        "$py" -u "$entry" --mode ura_cross_66 --suite suite_a_worn \
            --specialist_dance dance1_subj2_peak20s --eval_suites '' --budget_min 4 --num_rounds 6 \
            --collect_num_envs 2 --collect_expl_noise 0.02 --wm_steps_per_round 25 --policy_steps_per_round 30 \
            --wm_batch_size 64 --imag_batch_size 32 --lr_actor 1e-5 --alpha_bc 1 --imag_action_noise 0.05 \
            --sigma_pos 0.15 --sigma_rot 0.2 --wav_ckpt "$ckpt" --seed "${SEED:-42}" --save_dir "$out" ;;
    train|ddp|rotate)
        command=("$py" -u)
        if [[ $1 != train ]]; then
            command+=(-m torch.distributed.run --standalone --nproc_per_node=6)
        fi
        updates=30012
        rotation=100
        extra=()
        if [[ $1 == rotate ]]; then
            updates=30008
            rotation=4
            extra=(--num_envs_adam 64 --num_envs_zoo 48 --imag_batch_size 16 --wm_batch_size 32
                   --imag_steps_per_iter 2 --wm_steps_per_iter 2 --warmup_collect_steps 90)
        fi
        entry="$src/scripts/train_wav.py"
        if [[ -n ${URA_PRETRAIN_TAPE_MODE:-} ]]; then
            entry="$checks/pretrain_tape.py"
        fi
        "${command[@]}" "$entry" "${extra[@]}" --mode cross66 --adam_max_clips 800 \
            --total_updates "$updates" --imag_start_upd 80 --k_warmup_1 40 --k_warmup_4 100 \
            --resample_spec_every "$rotation" --log_every 1 --eval_every 100 --save_every 200 \
            --resume_ckpt "$ckpt" --resume_lr_peak 0.25 --resume_warmup_steps 300 \
            --rotate_after_eval --save_dir "$out" ;;
    *) exit 2 ;;
esac
