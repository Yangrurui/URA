"""Check archived receipts and recompute timing, accuracy and replay comparisons."""

import json
import math
import random
import re
from collections import Counter
from itertools import permutations
from statistics import mean, median

from summary import CLIP, ROOT, SEEDS, dance, read

OUT = ROOT / "v7"
COLUMNS = ("seconds", "zero_shot_cm", "global_cm", "local_cm", "joint_mae_rad", "final_nse_32", "reduction_pct")
CONTROL_SEEDS = (42, 43, 47)


def checked_run(stem, seed):
    data, options = dance(stem, seed)
    report = read(f"{stem}_{seed}/adapt_report")
    assert (options["mode"], options["suite"], options["policy_type"]) == ("ura_cross_66", "suite_a_worn", "external_pm")
    assert (options["num_rounds"], options["budget_min"], options["use_bf16"]) == (6, 4, True)
    assert (options["collect_num_envs"], options["wm_batch_size"], options["imag_batch_size"]) == (2, 64, 32)
    assert (options["wm_horizon"], options["imag_horizon"]) == (8, 32)
    for i, row in enumerate(report["rounds"], 1):
        assert row["round"] == i and row["total_steps_used"] == i * 2000
        assert row["wm_train"]["wm_cal_steps"] == 25 and row["policy_train"]["policy_steps"] == 30
        for key in ("wm_train", "policy_train", "wm_after", "wm_before"):
            assert all(math.isfinite(v) for v in row[key].values())
    data["joint_mae_rad"] = report["after"][CLIP]["joint_mae_rad"]
    data["final_nse_32"] = report["rounds"][-1]["wm_after"]["target_nse_32"]
    data["reduction_pct"] = 100 * (1 - data["global_cm"] / data["zero_shot_cm"])
    assert all(math.isfinite(v) for v in data.values()) and data["seconds"] > 0
    return data, options


def observations():
    trials = {}
    expected = None
    for seed in SEEDS:
        original = "paired_old" if seed < 48 else "block_old"
        base, config = checked_run(original, seed)
        fixed = {k: value for k, value in config.items() if k != "seed"}
        if expected is None:
            expected = fixed
        assert fixed == expected, seed
        trials[seed] = {"original": base}
        for label, stem in (("v6_archive", "release_v6"), ("v6", "v7/paired_v6"), ("v7", "v7/paired_v7")):
            data, actual = checked_run(stem, seed)
            assert config == actual, (stem, seed)
            trials[seed][label] = data
    return trials


def launch_order():
    """Verify co-location, alternating order and completion from the six launch logs."""
    first = {"v6": [], "v7": []}
    for gpu in range(6):
        lines = (OUT / f"paired_device_{gpu}.log").read_text().splitlines()
        events = [line.split() for line in lines if line.endswith((" START", " DONE"))]
        expected = []
        for seed in SEEDS[gpu::6]:
            order = ("speed7", "candidate") if (seed + seed // 6) % 2 else ("candidate", "speed7")
            first["v7" if order[0] == "speed7" else "v6"].append(seed)
            expected.extend((directory, str(seed), action) for directory in order for action in ("START", "DONE"))
        assert [(path.rsplit("/", 1)[-1], s, a) for _, path, s, a in events] == expected
        assert sum(f" GPU {gpu} used " in line for line in lines) == len(events) // 2
    return {key: sorted(seeds) for key, seeds in first.items()}


def describe(entries):
    return dict(medians={key: median(x[key] for x in entries) for key in COLUMNS},
                range_s=[f(x["seconds"] for x in entries) for f in (min, max)],
                mean_global_cm=mean(x["global_cm"] for x in entries),
                finished=sum(x["completion"] == 100 and x["fall"] == 0 for x in entries),
                success=sum(x["success"] == 100 for x in entries), count=len(entries))


def interval(values):
    ordered = sorted(values)
    return [ordered[500], ordered[19499]]


def compare(pairs):
    """Resample whole seed pairs. Bootstrap the same estimator used for each headline."""
    ratios = [x["seconds"] / y["seconds"] for x, y in pairs]
    rng = random.Random(92)
    differences = {key: [y[key] - x[key] for x, y in pairs] for key in ("global_cm", "local_cm")}
    sampled = {key: [] for key in differences}
    speeds = []
    for _ in range(20000):
        draw = rng.choices(range(len(pairs)), k=len(pairs))
        a, b = (median(pairs[i][side]["seconds"] for i in draw) for side in (0, 1))
        speeds.append(a / b)
        for key, values in differences.items():
            sampled[key].append(math.fsum(values[i] for i in draw) / len(draw))
    return dict(
        ratio_of_medians=median(x["seconds"] for x, _ in pairs) / median(y["seconds"] for _, y in pairs),
        median_ratio=median(ratios), ratio_range=[min(ratios), max(ratios)], ci95_ratio_of_medians=interval(speeds),
        error_changes={k: dict(mean=mean(v), ci95_mean=interval(sampled[k]), improved=sum(d < 0 for d in v))
                       for k, v in differences.items()},
    )


def operators(folder, release="v7"):
    meta = read(f"{release}/{folder}/samples")
    assert meta["mode"] == "graph" and meta["counts"] == dict(control=6000, calibration=150, actor=180)
    stats = {}
    for stage, name in (("actor", "graph_actor"), ("calibration", "graph_calibration"), ("control", "control")):
        trace = read(f"{release}/{folder}/{name}.operators")
        stats[stage] = dict(kernels=trace["kernels"], under_2us=trace["under_2us"]["n"],
                            kernel_ms=trace["kernel_ms"], median_us=trace["median_us"])
        if stage in meta["samples_ms"]:
            stats[stage]["median_replay_ms"] = median(meta["samples_ms"][stage])
    return dict(operations=stats, peak_allocated=meta["peak_bytes"], torch=meta["torch"], gpu=meta["gpu"])


def verify_training():
    for directory in ("gate42", "gate43", "final_off", "final_replay_nograph"):
        delta = read(f"v7/{directory}/delta")
        assert delta["passed"] and delta["rounds"] == [True] * 6
        for state, count in (("wav_state_dict", 163), ("pm_pi_state_dict", 26)):
            assert delta[state] == dict(total=count, mismatched=0, max_abs=0)
    ddp = read("v7/training_v7_2/diff")
    assert ddp == dict(identical=163, total=163, tensor_max_abs={}, log_changes=[])
    updates = read("v7/training_v7_2/train_log")
    assert [r["upd"] for r in updates] == list(range(30001, 30013))
    assert all(r["nan_skips"] == 0 and all(map(math.isfinite, r.values())) for r in updates)
    for seed in CONTROL_SEEDS:
        gradient = json.loads((OUT / f"final_probe{seed}.log").read_text())
        assert gradient == dict(fields=26, mismatches={})
    model = read("v7/final_model")
    assert set(model) == {"adam_v2_fp32", "adam_v2_bf16", "fourier_n1_fp32", "fourier_n1_bf16"}
    assert all(len(result) == 7 and set(result.values()) == {0} for result in model.values())
    controls = read("v7/final_control")
    assert all(r["physics_ticks"] == 4000 and r["poison_steps"] == 996 for r in controls.values())
    assert sum(r["torques"] for r in controls.values()) == 1200000
    assert set(read("v7/final_aged")["mismatches"].values()) == {0}


def stages(stem):
    data = read(stem + "/stages")
    seconds = {k: math.fsum(d) for k, d in data.items()}
    total = read(stem + "/adapt_report")["total_wall_s"]
    return dict(**seconds, other=total-math.fsum(seconds.values()), total=total)


def stage_samples():
    rows = {"v6": [stages("release_v6_profile_42")], "v7": [stages("v7/gate_stage")]}
    for version, prefix in (("v6", "final_stage_v6"), ("v7", "final_stage")):
        rows[version].extend(stages(f"v7/{prefix}_{s}") for s in CONTROL_SEEDS[1:])
    result = {}
    for version, samples in rows.items():
        result[version] = dict(by_seed=dict(zip(CONTROL_SEEDS, samples, strict=True)),
                               medians={k: median(x[k] for x in samples) for k in samples[0]})
    return result


def regression_summary():
    audits = [*read("v7/final_audits"), read("v7/final_audit6")]
    checks = [check for suite in audits for check in suite["checks"]]
    assert len(checks) == 29
    obligations = read("v7/proofs")["obligations"]
    assert all(x["premises"] == "sat" and x["negation"] in ("sat", "unsat") for x in obligations)
    suite = (OUT / "verify_supplement/properties.log").read_text()
    cpu = (OUT / "cpu_supplement/properties.log").read_text()
    passed = list(map(int, re.findall(r"(\d+) passing, 0 failing", suite)))
    modes = (OUT / "mode_final.log").read_text().splitlines()
    assert len(modes) == 6 and all(line.endswith(" OK 195 transitions") for line in modes)
    return dict(tests=int(re.search(r"(\d+) passed", suite)[1]), properties=len(passed), examples=sum(passed),
                cpu_passed=int(re.search(r"(\d+) passed", cpu)[1]), cpu_skipped=int(re.search(r"(\d+) skipped", cpu)[1]),
                mutations=len(read("v7/verify_final/mutations")), proofs=Counter(o["negation"] for o in obligations),
                audits=Counter(x["status"] for x in checks),
                exceptions=[x["name"] for x in checks if x["status"] != "PASS"])


def aged_repeats(prefix, versions, blocks, repeats):
    """Keep the two-sided thresholds from audit 5.4. Count high and low failures separately."""
    trials = {v: [] for v in versions}
    orders = []
    archived = read("v7/aged_order_0/original")["reported"]
    for gpu in range(blocks):
        folder = f"{prefix}_{gpu}"
        events = [line.split()[1:] for line in (OUT / folder / "order.log").read_text().splitlines()]
        order = tuple(v for v, _, tag in events if tag == "START")
        assert sorted(order) == sorted(versions)
        assert events == [[v, str(gpu), tag] for v in order for tag in ("START", "DONE")]
        orders.append(order)
        for v in order:
            runs = read(f"v7/{folder}/{v}")
            assert runs["device"] == str(gpu) and len(runs["trials"]) == repeats
            assert runs["reported"] == archived and archived["num_clips"] == 5
            assert runs["source"].split("/")[-3] == {"original": "URA-repro", "v6": "candidate"}.get(v, "speed7")
            trials[v].extend(runs["trials"])
    if blocks == len(versions):
        assert all(sorted(column) == sorted(versions) for column in zip(*orders, strict=True))
        assert sorted(pair for order in orders for pair in zip(order, order[1:])) == sorted(permutations(versions, 2))
    else:
        assert sorted(orders) == sorted(permutations(versions))
    result = {}
    for version, rows in trials.items():
        comp = [x["completion_pct"] for x in rows]
        errors = [x - archived["completion_pct"] for x in comp]
        local = [abs(r["mpjpe_cm"] - archived["mpjpe_cm"]) for r in rows]
        assert all((abs(diff) <= 10 and err <= 1.5) == r["passed_5_4"]
                   for diff, err, r in zip(errors, local, rows, strict=True))
        result[version] = dict(count=len(rows), passed=sum(x["passed_5_4"] for x in rows),
                               high=sum(x > 10 for x in errors), low=sum(x < -10 for x in errors),
                               outside_local=sum(x > 1.5 for x in local),
                               completion_median=median(comp), completion_range=[min(comp), max(comp)],
                               fall_median=median(r["fall_rate_pct"] for r in rows),
                               global_median=median(r["g_mpjpe_cm"] for r in rows),
                               local_median=median(r["mpjpe_cm"] for r in rows))
    return result


def summarize():
    if not __debug__:
        raise RuntimeError("Use Python without -O so the receipt checks run.")
    verify_training()
    runs = observations()
    series = {key: describe([row[key] for row in runs.values()]) for key in next(iter(runs.values()))}
    comparisons = {key: compare([(r[key], r["v7"]) for r in runs.values()])
                   for key in ("original", "v6_archive", "v6")}
    controls = {}
    for version in ("original", "v6"):
        controls[version] = {}
        for s in CONTROL_SEEDS:
            fresh, cfg = checked_run(f"v7/fresh_{version}", s)
            assert cfg == checked_run("v7/paired_v7", s)[1]
            controls[version][s] = fresh
    physics = [read(f"v7/final_physics_{s}/physics") for s in CONTROL_SEEDS]
    assert all(d["collection"]["n"] == 5997 and d["evaluation"]["n"] == 1992 for d in physics)
    total = median(d["collection"]["total_s"] + d["evaluation"]["total_s"] for d in physics)
    return dict(series=series, comparisons=comparisons, controls=controls, ran_first=launch_order(),
                target_s=series["original"]["medians"]["seconds"] / 100, median_measured_physics_s=total,
                operators=dict(v6=operators("trace_v6"), v7=operators("gate_trace"), v7_check=operators("final_graph_43")),
                stages=stage_samples(), regression=regression_summary(),
                aged=aged_repeats("aged_order", ("original", "v6", "v7"), 6, 4),
                aged_controls=aged_repeats("aged_controls", ("v6", "v7", "sensors", "legacy"), 4, 12),
                by_seed=runs)


if __name__ == "__main__":
    report = summarize()
    print(json.dumps(report, indent=2, allow_nan=False))
