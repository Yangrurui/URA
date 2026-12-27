#!/usr/bin/env bash
# Run in the final s92 output directory. All relative names refer to that directory.
set -euo pipefail
files=(
    paired_device_{0..5}.log paired_resume_3.log paired_times.txt
    paired_v{7,8}_{42..59}{.log,/adapt_report.json,/adapted_policy.pt}
    confirm_device_{0..5}.log
    confirm/{original,v7,stock,v8}_{42..59}{.log,/adapt_report.json,/adapted_policy.pt}
    profile_{device_0,device_1,device_2,device_4,device_5,solve42,graph42}.log
    profile/{physics,solver,stage}_v{7,8}_{42,43,47}{.log,/adapt_report.json,/adapted_policy.pt}
    profile/physics_v{7,8}_{42,43,47}/physics.json
    profile/solver_v{7,8}_{42,43,47}/solver.json
    profile/stage_v{7,8}_{42,43,47}/stages.json
    profile/graph_v{7,8}_42{.log,/adapt_report.json,/adapted_policy.pt,/samples.json}
    profile/graph_v{7,8}_42/{control,graph_actor,graph_calibration}.{trace,operators}.json
    frozen/seed_{42..59}/{evaluation.log,results.json}
    frozen_device_{0..5}.log
    final_r{42,43}{.log,/adapt_report.json,/adapted_policy.pt,/delta.json}
    final_{ordered,natural,control,newton,dynamics,substeps,substeps_ordered,aged,assembly,assembly_ordered}.json{,.log}
    final_{model,audits,audit6}.json final_{audits,audit6,assembly_test,diagnostic_tests,modes,ddp,verify,cpu}.log
    final_probe{42,43,47,49}.log final_ddp/{ckpt_latest.pt,train_log.json,diff.json}
    final_verify/{properties.log,zoo.log,integrity.log,size.json,signatures.json,contracts.json,proofs.json,mutations.json}
    final_cpu/properties.log
    ../validation/{paired_old_{42..47},block_old_{48..59}}/{adapt_report.json,adapted_policy.pt}
    ../validation/release_v6_replay/{adapt_report.json,adapted_policy.pt}
    ../speed7_runs/v6_record43/{adapt_report.json,adapted_policy.pt}
    ../validation/n1.pt ../speed7_runs/reference.pt
    ../validation/rounds_42/round_{1..6}.pt ../speed7_runs/rounds_43/round_{1..6}.pt
    ../validation/ddp_draws/{0..5}/batch_{0..37}.pt
    ../validation/release_batches_old/{ckpt_latest.pt,train_log.json}
    /root/autodl-tmp/URA-repro-data/phase5_1a_scale30k/run_20k_to_30k/ckpt_30000.pt
    /root/PartyMimic/logs/adam_v2_avatar_v1_k1_s2r_v4_strong_fast_250k_s0/ckpt_250000.pt
)
sha256sum -- "${files[@]}"
