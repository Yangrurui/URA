"""Compute performance, quality and coverage from archived receipts with the standard library."""

import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent / "results"
CLIP = "dance1_subj2_peak20s"
SEEDS = range(42, 60)


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text())


def dance(stem, seed):
    report = read(f"{stem}_{seed}/adapt_report")
    options = report["config"]
    assert options["seed"] == seed and options["specialist_clip_id"] == CLIP
    assert report["total_target_steps_used"] == report["max_target_steps_budget"] == 12000
    assert [r["steps_collected"] for r in report["rounds"]] == [2000] * 6
    after = report["after"][CLIP]
    return dict(seconds=report["total_wall_s"], global_cm=after["g_mpjpe_cm"], local_cm=after["mpjpe_cm"],
                completion=after["completion_pct"], fall=after["fall_rate_pct"], success=after["success_rate_pct"],
                zero_shot_cm=report["before"][CLIP]["g_mpjpe_cm"]), {k:v for k,v in options.items() if k != "save_dir"}


def paired(seed, release):
    before, old_cfg = dance("paired_old" if seed < 48 else "block_old", seed)
    after, new_cfg = dance(release or ("validated" if seed < 48 else "block_new"), seed)
    assert old_cfg == new_cfg
    return dict(seed=seed, old=before, new=after, speed=before["seconds"] / after["seconds"])


def characterize(rows):
    result = {}
    for key in ("old", "new"):
        entries = [r[key] for r in rows]
        result[key] = {k: median(x[k] for x in entries) for k in entries[0]}
        result[key]["num_finished"] = sum(r["completion"] == 100 and r["fall"] == 0 for r in entries)
        result[key]["num_success"] = sum(r["success"] == 100 for r in entries)
    result["ratio_of_medians"] = result["old"]["seconds"] / result["new"]["seconds"]
    result["paired_median_ratio"] = median(r["speed"] for r in rows)
    result["speed_range"] = [f(r["speed"] for r in rows) for f in (min, max)]
    for key in ("global_cm", "local_cm"):
        delta = [r["new"][key] - r["old"][key] for r in rows]
        rng = random.Random(92)
        samples = sorted(sum(rng.choices(delta, k=len(rows))) / len(rows) for _ in range(20000))
        result[key] = dict(mean_change=mean(delta), mean_ci95=[samples[500], samples[19499]],
                           better=sum(d < 0 for d in delta), paired_median=median(delta))
    result["pairs"] = rows
    return result


def timings():
    before, after = (read("release_v3_bench/" + name) for name in ("before", "after"))
    assert before["fixed_scores"] == after["fixed_scores"]
    ms = {"first_delta": [d["first_delta_ms"] for d in (before, after)]}
    for name, item in before.items():
        if isinstance(item, dict) and "median_ms" in item:
            ms[name] = [item["median_ms"], after[name]["median_ms"]]
    ms["reference"] = [read("release_v3_bench/" + label)["median_ms"] for label in ("original_ref", "after_ref")]
    ms["control"] = [read("release_v3_bench/" + label + "_step")["total"] for label in ("before", "after")]
    for length, item in read("release_v4_gae").items():
        assert item["max_abs"] == 0
        ms["gae_" + length] = [item[version]["median_ms"] for version in ("serial", "scan")]
    return {k: dict(old_ms=a, new_ms=b, speed=a/b) for k, (a,b) in ms.items()}


def safety():
    proofs = read("release_v6_properties/proofs")["obligations"]
    assert all(x["premises"] == "sat" and x["negation"] in ("sat", "unsat") for x in proofs)
    log = (ROOT / "release_v6_properties/properties.log").read_text()
    examples = list(map(int, re.findall(r"(\d+) passing, 0 failing", log)))
    suites = [*read("release_v6_audits"), read("release_v6_6")]
    return dict(proofs=Counter(x["negation"] for x in proofs), mutations=len(read("release_v6_properties/mutations")),
                tests=int(re.search(r"(\d+) passed", log)[1]), cases=sum(examples), properties=len(examples),
                audits=Counter(x["status"] for suite in suites for x in suite["checks"]),
                failures=[x["name"] for suite in suites for x in suite["checks"] if x["status"] != "PASS"])


def training():
    out = {}
    for name in ("original_train", "release_v2_train", "original_ddp", "release_v2_ddp", "release_v2_rotate", "release_v2_absolute"):
        rows = read(name + "/train_log")
        assert rows[0]["upd"] == 30001 and rows[-1]["upd"] in (30008, 30012)
        assert all(math.isfinite(value) for row in rows for value in row.values())
        out[name] = {k: rows[-1][k] for k in ("upd", "elapsed_s", "nan_skips", "nse_8", "nse_32", "leg_rmse_32")}
    return out


def repeats(version):
    prefix = {"archive": "/root/URA-repro/", "candidate": "/root/URA-repro/optimization/candidate/"}[version]
    aged, n1 = [], []
    for gpu in (0, 2):
        data = read(f"release_v2_aged_{version}_{gpu}")
        assert data["source"] == prefix + "ura/__init__.py" and len(data["trials"]) == 12
        aged.extend(data["trials"])
    for gpu in (3, 5):
        data = read(f"release_v2_n1_{version}_{gpu}")
        assert data["source"] == prefix + "scripts/run_step3_unseen_policy.py" and len(data["trials"]) == 6
        n1.extend(data["trials"])
    completion = [entry["completion_pct"] for entry in aged]
    return dict(
        aged_trials=len(aged), aged_pass=sum(entry["passed_5_4"] for entry in aged),
        aged_completion_pct=[f(completion) for f in (min, median, max)],
        aged_local_cm=median(entry["mpjpe_cm"] for entry in aged),
        n1_trials=len(n1), n1_success_pct={k: Counter(t[k]["success_rate_pct"] for t in n1)
                                            for k in ("zero", "adapted")},
    )


def baselines(stem):
    result = read(stem)
    assert result["budget_min"] == 4 and result["seed"] == 0
    suites = {f"{condition}/zero": group for condition, group in result["zeroshot"].items()}
    for condition, policies in result["mf_ppo"].items():
        for role, record in policies.items():
            assert record["steps_used"] == 12000 and len(record["train_history"]) == 4
            suites[f"{condition}/{role}"] = record["eval"]
    assert len(suites) == 7
    return {name: {task: item["summary"] for task, item in group.items()} for name, group in suites.items()}


def held_out(version, *, confirm=False):
    trials = []
    by_device = []
    for gpu in range(6):
        batch = []
        for block in range(4 if confirm else 1):
            root = f"release_v4_confirm/card_{gpu}/block_{block}/" if confirm else ""
            group = read(root + f"release_v4_holdout_{version}_{gpu}")
            assert group["device"] == str(gpu) and len(group["trials"]) == 4
            assert ("optimization/candidate/" in group["source"]) == (version != "archive")
            batch.extend(group["trials"])
        by_device.append(mean(t["fall_rate_pct"] for t in batch))
        trials.extend(batch)
    for row in trials:
        assert row["suite"] == "held_out" and row["num_clips"] == 10
        assert len({e["clip_id"] for e in row["per_clip"]}) == 10
        assert row["fall_rate_pct"] == 10 * sum(e["fell"] for e in row["per_clip"])
        completed = mean(100 * t["alive_steps"] / t["total_steps"] for t in row["per_clip"])
        assert math.isclose(row["completion_pct"], completed)
        passed = round(row["completion_pct"], 2) >= 88 and round(row["fall_rate_pct"], 2) <= 20
        assert row["passed_6_4_held_out"] == passed
    return dict(count=len(trials), passed=sum(t["passed_6_4_held_out"] for t in trials),
                falls=Counter(t["fall_rate_pct"] for t in trials),
                mean_fall_pct=mean(t["fall_rate_pct"] for t in trials),
                fall_pct_by_device=by_device,
                falls_per_clip=Counter(e["clip_id"] for t in trials for e in t["per_clip"] if e["fell"]),
                completion=[f(t["completion_pct"] for t in trials) for f in (min, median, max)])


def log_changes(stem):
    before = read("replay_old_42/adapt_report")["rounds"]
    after = read(stem + "/adapt_report")["rounds"]
    changes = []
    for left, right in zip(before, after, strict=True):
        assert left.keys() == right.keys()
        for key in left.keys() - {"round_wall_s", "policy_train"}:
            assert left[key] == right[key]
        assert left["policy_train"].keys() == right["policy_train"].keys()
        changes.extend((left["round"], k, v, right["policy_train"][k])
                       for k, v in left["policy_train"].items() if v != right["policy_train"][k])
    return changes


def main():
    prior = [paired(seed, None) for seed in SEEDS]
    current = [paired(seed, "release_v6") for seed in SEEDS]
    result = dict(release=characterize(current), first_six=characterize(prior[:6]),
                  crossover=characterize(prior[6:]), all_earlier=characterize(prior), micro=timings(),
                  verification=safety(), training=training(), code={k:v["totals"] for k,v in read("size").items()})
    ppo = read("release_v4_ppo_diff")
    assert ppo["identical"] == ppo["total"] and not any(ppo["maximum"].values())
    result["ppo_replay"] = ppo
    result["short_replay"] = read("release_v6_coverage/short_match")
    result["zoo_diff"] = read("release_v6_zoo_diff")
    result["coverage"] = read("release_v6_coverage/coverage")["totals"]
    result["pilot"] = characterize([paired(seed, "release_v5") for seed in SEEDS])
    result["pilot_log_changes"] = log_changes("release_v5_replay")
    result["log_changes"] = log_changes("release_v6_replay")
    assert not result["log_changes"]
    result["baselines"] = {"historical": baselines("release_original_baselines"),
                           "candidate": baselines("release_v4_baselines/baselines_full_report")}
    result["repeats"] = {key: repeats(key) for key in ("archive", "candidate")}
    result["held_out"] = {key: held_out(key) for key in ("archive", "candidate", "strict", "vector", "graph")}
    result["confirmation"] = {key: held_out(key, confirm=True) for key in ("archive", "candidate")}
    result["shared_physics"] = read("release_v4_shadow")
    assert not any(result["shared_physics"]["mismatches"].values())
    timers = [read(f"release_v2_profile_{seed}/stages") for seed in range(42, 45)]
    result["stage_median_s"] = {key: median(sum(row[key]) for row in timers) for key in timers[0]}
    result["fixed_eval"] = read("release_v2_fixed")
    result["ddp_replay"] = read("release_v2_training_diff")
    assert result["ddp_replay"]["identical"] == result["ddp_replay"]["total"]
    assert not result["ddp_replay"]["log_changes"]
    result["adaptation_replay"] = read("release_v6_all_match")["identical_tensors"]
    assert result["adaptation_replay"] == {"wav_state_dict": 163, "pm_pi_state_dict": 26}
    (ROOT / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Measured", len(current), "pairs, ratio of medians", result["release"]["ratio_of_medians"])


if __name__ == "__main__":
    main()
