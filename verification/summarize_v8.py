"""Rebuild the optimization results from the raw reports, without loading any weights."""

import hashlib
import json
import math
from collections import Counter
from datetime import datetime
from statistics import median

from frozen_summary import frozen_scores
from summary import ROOT, SEEDS, read
from summarize_v7 import CONTROL_SEEDS, checked_run, compare, describe, operators, stages

OUT = ROOT / "v8"


def unix_time(stamp):
    return datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%S%z").timestamp()


def launch_order():
    # The idle guard interrupted GPU 3 after v8 seed 51. The v7 continuation
    # logged directly to its workload log. Use filesystem timestamps for all 36.
    times = {}
    for line in (OUT / "paired_times.txt").read_text().splitlines():
        path, start, end = line.split()
        _, version, seed = path.removesuffix(".log").split("_")
        times[version, int(seed)] = int(start), int(end)
    assert len(times) == 2 * len(SEEDS)
    first = {"v7": [], "v8": []}
    for gpu in range(6):
        lines = (OUT / f"paired_device_{gpu}.log").read_text().splitlines()
        if gpu == 3:
            assert lines[-1] == "GPU 3 is busy"
            lines += (OUT / "paired_resume_3.log").read_text().splitlines()
        events = [line.split() for line in lines if line.endswith((" START", " DONE"))]
        expected, last = [], 0
        for seed in SEEDS[gpu::6]:
            order = ("v8", "v7") if (seed + seed // 6) % 2 else ("v7", "v8")
            first[order[0]].append(seed)
            for version in order:
                start, end = times[version, seed]
                assert last <= start < end
                last = end
                if (version, seed) != ("v7", 51):
                    expected.extend([(version, str(gpu), str(seed), event) for event in ("START", "DONE")])
        assert [tuple(x[1:]) for x in events] == expected
        for stamp, version, _, s, edge in events:
            t = unix_time(stamp)
            assert abs(t - times[version, int(s)][edge == "DONE"]) <= 3
    assert all(len(x) == 9 for x in first.values())
    return first


def paired_runs():
    runs = {}
    fixed = None
    for seed in SEEDS:
        stem = "paired_old" if seed < 48 else "block_old"
        original, cfg = checked_run(stem, seed)
        settings = {k: v for k, v in cfg.items() if k != "seed"}
        if fixed is None:
            fixed = settings
        assert settings == fixed
        runs[seed] = dict(original=original)
        for version in ("v7", "v8"):
            result, options = checked_run(f"v8/paired_{version}", seed)
            assert options == cfg, (version, seed)
            runs[seed][version] = result
    series = {k: describe([row[k] for row in runs.values()]) for k in ("original", "v7", "v8")}
    comparisons = {k: compare([(row[k], row["v8"]) for row in runs.values()]) for k in ("original", "v7")}
    return dict(ran_first=launch_order(), series=series, comparisons=comparisons, by_seed=runs)


def physics_seconds(version, seed):
    data = read(f"v8/profile/physics_{version}_{seed}/physics")
    assert (data["collection"]["controls"], data["evaluation"]["controls"]) == (6000, 1998)
    assert (data["collection"]["n"], data["evaluation"]["n"]) == (5997, 1992)
    assert all(0 < row["median_ms"] <= row["p95_ms"] for row in data.values())
    return math.fsum(row["total_s"] for row in data.values())


def profile(version):
    times, phases, counts = {}, {}, Counter()
    for seed in CONTROL_SEEDS:
        cfg = checked_run("v8/paired_v8", seed)[1]
        for stem in ("physics", "solver", "stage"):
            assert checked_run(f"v8/profile/{stem}_{version}", seed)[1] == cfg
        times[seed] = physics_seconds(version, seed)
        data = read(f"v8/profile/solver_{version}_{seed}/solver")
        assert set(data) == {"collection", "evaluation"}
        assert [data[k]["substeps"] for k in ("collection", "evaluation")] == [23988, 7968]
        phases[seed] = Counter()
        for group in data.values():
            n, hist = group["substeps"], group["hist"]
            assert hist["overflow"] == {"0": n}
            assert all(sum(v.values()) == n for v in hist.values())
            counts.update(hist["max_iterations"])
            for label, record in group["stages"].items():
                assert record["n"] == n and record["total_s"] > 0
                phases[seed][label] += record["total_s"]
    scoped = [stages(f"v8/profile/stage_{version}_{seed}") for seed in CONTROL_SEEDS]
    return dict(
        physics_by_seed_s=times, physics_s=median(times.values()),
        stages_s={key: median(item[key] for item in scoped) for key in scoped[0]},
        solver_phases_s={key: median(row[key] for row in phases.values()) for key in phases[42]},
        instrumented_substeps=sum(counts.values()), max_iterations=dict(sorted(counts.items())),
    )


def controlled_solves():
    report = {}
    for label in ("ordered", "natural"):
        rows = read("v8/final_" + label)
        assert {r["width"] for r in rows} == {1, 2}
        assert all(row["ordered"] == (label == "ordered") for row in rows)
        assert all(row["substeps"] == 4 * 2000 and row["solves"] == row["width"] * row["substeps"] for row in rows)
        totals = [math.fsum(x) for x in zip(*(r["total_ms"] for r in rows), strict=True)]
        result = dict(solves=sum(row["solves"] for row in rows), total_ms=totals,
                      speedup=(totals[0] + totals[1]) / (2 * totals[2]))
        for branch in ("repeat", "candidate"):
            data = [row["differences"][branch] for row in rows]
            result[branch] = {k: dict(different=sum(row[k]["different"] for row in data),
                                      max_abs=max(row[k]["max_abs"] for row in data)) for k in data[0]}
            if label == "ordered":
                assert all(v == dict(different=0, max_abs=0) for v in result[branch].values())
        report[label] = result
    return report


def confirmation():
    arms = ("original", "v7", "stock", "v8")
    order, rows, wall = {}, {}, {}
    for gpu in range(6):
        lines = (OUT / f"confirm_device_{gpu}.log").read_text().splitlines()
        events = [line.split() for line in lines if line.endswith((" START", " DONE"))]
        assert len(events) == 24
        for start, end in zip(events[::2], events[1::2], strict=True):
            stamp, arm, card, name, event = start
            assert card == str(gpu) and arm in arms and event == "START"
            assert end[1:] == [arm, card, name, "DONE"] and end[0] > stamp
            seed = int(name)
            wall.setdefault(seed, {})[arm] = unix_time(end[0]) - unix_time(stamp)
            assert seed in SEEDS and seed % 6 == gpu
            order.setdefault(seed, []).append(arm)
    assert sorted(order) == list(SEEDS)
    for seq in order.values():
        assert len(seq) == 4 and set(seq) == set(arms)
    for i, a in enumerate(arms):
        for b in arms[i+1:]:
            assert sum(seq.index(a) < seq.index(b) for seq in order.values()) == 9
    for seed in SEEDS:
        rows[seed] = {}
        cfg = checked_run("v8/paired_v8", seed)[1]
        for arm in arms:
            run, params = checked_run(f"v8/confirm/{arm}", seed)
            assert params == cfg
            rows[seed][arm] = run
    series = {k: describe([row[k] for row in rows.values()]) for k in arms}
    comparisons = {k: compare([(row[k], row["v8"]) for row in rows.values()]) for k in arms[:-1]}
    launch = {arm: median(event[arm] for event in wall.values()) for arm in arms}
    assert all(wall[s][arm] >= rows[s][arm]["seconds"] - 1 for s in SEEDS for arm in arms)
    return dict(order=order, series=series, comparisons=comparisons, by_seed=rows, process_medians_s=launch)


def integration():
    results = {}
    for name in ("final_substeps", "final_substeps_ordered"):
        records = read("v8/" + name)
        assert [(r["profile"], r["width"]) for r in records] == [("suite_b_aged", 1), ("suite_a_worn", 2)]
        for r in records:
            assert r["steps"] == 1500 and r["solves"] == 6000 * r["width"]
            assert len(r["exact_fields"]) == 10 and r["max_constraints"] <= 384
        phases = {}
        for key in ("repeat", "candidate"):
            values = [r["differences"][key] for r in records]
            phases[key] = {field: dict(different=sum(v[field]["different"] for v in values),
                                       max_abs=max(v[field]["max_abs"] for v in values)) for field in values[0]}
        results[name] = dict(solves=sum(r["solves"] for r in records), **phases)
    return results


def assembly():
    summary = {}
    for name in ("final_assembly", "final_assembly_ordered"):
        rows = read("v8/" + name)
        assert [r["solves"] for r in rows] == [6000, 12000]
        totals = {}
        for mode in ("repeat", "candidate"):
            checks = [r["assembly"][mode] for r in rows]
            keys = ("reordered_or_changed", "changed_multiset")
            totals[mode] = {k: sum(c[k] for c in checks) for k in keys}
            for row, c in zip(rows, checks, strict=True):
                assert 0 <= c["changed_multiset"] <= c["reordered_or_changed"] <= row["solves"]
                assert len(row["exact_fields"]) == 10 and row["max_constraints"] <= 384
            totals[mode]["acc_different"] = sum(r["differences"][mode]["acc"]["different"] for r in rows)
            totals[mode]["acc_different_on_equal_rows"] = sum(c["different_on_equal_rows"]["acc"] for c in checks)
        summary[name] = totals
    return summary


def check_training():
    for seed in (42, 43):
        change = read(f"v8/final_r{seed}/delta")
        assert change["passed"] and change["rounds"] == [True] * 6
        for key, n in (("wav_state_dict", 163), ("pm_pi_state_dict", 26)):
            assert change[key] == dict(total=n, mismatched=0, max_abs=0)
    ddp = read("v8/final_ddp/diff")
    assert ddp == dict(identical=163, total=163, tensor_max_abs={}, log_changes=[])
    history = read("v8/final_ddp/train_log")
    assert [v["upd"] for v in history] == list(range(30001, 30013))
    assert all(r["nan_skips"] == 0 and all(map(math.isfinite, r.values())) for r in history)
    for probe in (42, 43, 47, 49):
        data = json.loads((OUT / f"final_probe{probe}.log").read_text())
        assert data == dict(fields=26, mismatches={})
    model = read("v8/final_model")
    assert set(model) == {f"{body}_{fp}" for body in ("fourier_n1", "adam_v2") for fp in ("bf16", "fp32")}
    assert all(len(d) == 7 and set(d.values()) == {0} for d in model.values())
    modes = (OUT / "final_modes.log").read_text().splitlines()
    assert len(set(modes)) == 6 and all(s.endswith(" OK 195 transitions") for s in modes)
    return dict(replay_seeds=[42, 43], identical_tensors_per_seed=189, ddp_updates=len(history),
                identical_ddp_tensors=ddp["identical"], model_fields=28, imagination_probes=4, smoke_modes=len(modes))


def check_physics():
    primitives = read("v8/final_newton")
    assert [d["worlds"] for d in primitives] == [1, 2]
    for row in primitives:
        assert (row["cases"], row["directions"], row["implicit"]) == (112, 224, 112)
        assert row["atol"] == row["rtol"] == 0 and row["grad_dot_rtol"] == 2e-6
        assert set(row["constraint_counts"]) >= {0, 383, 384, 385}
    dynamics = read("v8/final_dynamics")
    assert [d["width"] for d in dynamics] == [1, 2]
    for row in dynamics:
        assert (row["samples"], row["drive_cases"], row["contact_cases"]) == (100, 100, 28)
        assert row["atol"] == row["rtol"] == 0 and row["fallbacks"] == 16
    controls = read("v8/final_control")
    for row in controls.values():
        small = row["width"] in (1, 2)
        assert row["physics_ticks"] == 4000 and row["poison_steps"] == 996
        assert row["specialized"] == small and row["scratch_poison_steps"] == (996 if small else 0)
        assert row["goals"] == (2000 if row["width"] == 2 else 0)
    n = sum(r["torques"] for r in controls.values())
    assert n == 1400000
    aged = read("v8/final_aged")
    assert set(aged["mismatches"].values()) == {0} and aged["torque_values"] == 999000
    return dict(torques=n, shared_aged_torques=aged["torque_values"], controls=controls,
                dynamics=dynamics, primitives=primitives, controlled=controlled_solves(), substeps=integration(), assembly=assembly())


def check_receipts():
    """Rehash each archived file mirrored in the local report, including the original JSONs."""
    rows = (OUT / "artifacts.sha256").read_text().splitlines()
    mirrored = 0
    seen = set()
    for entry in rows:
        digest, name = entry.split("  ", 1)
        assert name not in seen and len(digest) == 64
        seen.add(name)
        if name.startswith("../validation/"):
            local = ROOT / name.removeprefix("../validation/")
        elif name.startswith(("/", "../")):
            continue
        else:
            local = OUT / name
        if local.is_file():
            assert hashlib.sha256(local.read_bytes()).hexdigest() == digest, name
            mirrored += 1
    assert mirrored >= 18 * 8
    return dict(files=len(rows), mirrored=mirrored)


def check_verification():
    signatures = read("v8/final_verify/signatures")
    assert signatures == dict(checked=365, changed={}, missing=[])
    contracts = read("v8/final_verify/contracts")
    assert contracts["identical_cli_configs"] == 7 and contracts["valid_morphologies"] == 68
    obligations = read("v8/final_verify/proofs")["obligations"]
    assert all(x["premises"] == "sat" for x in obligations)
    proofs = Counter(x["negation"] for x in obligations)
    assert proofs == {"unsat": 94, "sat": 42}
    mutants = read("v8/final_verify/mutations")
    assert len(mutants) == 23 and all(x["witness"] is not None for x in mutants.values())
    audits = read("v8/final_audits") + [read("v8/final_audit6")]
    counts = Counter(c["status"] for a in audits for c in a["checks"])
    assert counts == {"PASS": 29}
    assert "ZOO AUDIT SUMMARY: PASS=4 FAIL=0 SKIP=0" in (OUT / "final_verify/zoo.log").read_text()
    gpu = (OUT / "final_verify/properties.log").read_text().strip().splitlines()[-1]
    cpu = (OUT / "final_cpu/properties.log").read_text().strip().splitlines()[-1]
    assert gpu.startswith("71 passed, 1 warning") and cpu.startswith("58 passed, 13 skipped")
    diagnostic = (OUT / "final_diagnostic_tests.log").read_text().strip().splitlines()[-1]
    assert diagnostic.startswith("5 passed, 9 subtests passed")
    changes = read("v8/final_verify/size")["production"]["totals"]
    assert changes["after"] == changes["before"] - changes["removed"] + changes["added"]
    return dict(public_api=signatures["checked"], contracts=contracts, proofs=proofs, mutants=len(mutants),
                audits=counts, zoo_checks=4, gpu=gpu, cpu=cpu, diagnostics=diagnostic, production_lines=changes)


def graph_operations(version):
    parent = f"graph_{version}_42"
    result = operators(parent, "v8/profile")
    cfg = checked_run("v8/paired_v8", 42)[1]
    assert checked_run(f"v8/profile/graph_{version}", 42)[1] == cfg
    for phase, details in result["operations"].items():
        name = "control" if phase == "control" else f"graph_{phase}"
        trace = read(f"v8/profile/{parent}/{name}.operators")
        buckets = trace["families"]
        assert sum(x["n"] for x in buckets.values()) == trace["kernels"]
        assert abs(math.fsum(x["ms"] for x in buckets.values()) - trace["kernel_ms"]) <= 0.001
        if phase != "control":
            assert set(buckets) >= {"attention", "gemm", "split_k", "pointwise"}
        details["families"] = buckets
    return result


def costs(paired, profiles):
    a, b = profiles["v7"], profiles["v8"]
    old = paired["series"]["original"]["medians"]["seconds"]
    wall = paired["series"]["v8"]["medians"]["seconds"]
    physics = b["physics_s"]
    solve = b["solver_phases_s"]["solve"]
    policy = b["stages_s"]["_imagination_policy_and_critic_update"]
    return dict(target_s=old / 100, additional_speed_needed=100 * wall / old,
                physics_ratio=a["physics_s"] / physics, newton_ratio=a["solver_phases_s"]["solve"] / solve,
                seconds_without_physics_estimate=wall - physics, ratio_without_physics_estimate=old / (wall - physics),
                policy_s=policy, ratio_if_only_policy_remains=old / policy)


def main():
    if not __debug__:
        raise RuntimeError("The receipt checks need Python assertions enabled")
    paired = paired_runs()
    profiles = {version: profile(version) for version in ("v7", "v8")}
    graph = {v: graph_operations(v) for v in profiles}
    repeated = confirmation()
    results = dict(paired=paired, confirmation=repeated, profiles=profiles, graph=graph, frozen=frozen_scores(),
                   costs=costs(paired, profiles), confirmation_costs=costs(repeated, profiles),
                   training=check_training(), physics=check_physics(),
                   verification=check_verification(), artifacts=check_receipts())
    print(json.dumps(results, allow_nan=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
