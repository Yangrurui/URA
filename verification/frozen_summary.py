"""Paired evaluation-only contrasts. Keep all policies and repetitions of a seed together."""

import math
import random
from statistics import mean, median

from summary import ROOT, SEEDS, read
from summarize_v7 import interval

SOURCES = ("paired_original", "paired_v7", "paired_v8", "confirm_original",
           "confirm_v7", "confirm_stock", "confirm_v8")


def contrast(differences):
    assert len(differences) == len(SEEDS)
    n = len(differences)
    random_source = random.Random(92)
    draws = (math.fsum(random_source.choices(differences, k=n)) / n for _ in range(20000))
    return {"mean_cm": mean(differences), "ci95_cm": interval(draws),
            "median_cm": median(differences), "improved": sum(x < 0 for x in differences)}


def checked_seed(seed, hashes):
    sample = read(f"v8/frozen/seed_{seed}/results")
    assert sample["seed"] == seed and list(sample["policies"]) == list(SOURCES)
    measures = {}
    for i, (key, policy) in enumerate(sample["policies"].items()):
        group, arm = key.split("_")
        path = f"confirm/{arm}_{seed}"
        if group == "paired":
            path = f"paired_{arm}_{seed}"
        if key == "paired_original":
            prefix = "paired_old" if seed < 48 else "block_old"
            path = f"../validation/{prefix}_{seed}"
        assert policy["sha256"] == hashes[path + "/adapted_policy.pt"]
        visits = policy["visits"]
        first = bool((seed + i) % 2)
        assert [item["fast"] for item in visits] == [first, not first, not first, first]
        assert all(all(map(math.isfinite, v.values())) for v in visits)
        measures[key] = {name: [v for v in visits if v["fast"] == fast]
                         for name, fast in (("normal", False), ("fast", True))}
    return measures


def summarize(inputs):
    scores, repeats = {}, {}
    for path in ("normal", "fast"):
        pairs = [trial[path] for trial in inputs]
        scores[path] = [mean(v["global_cm"] for v in pair) for pair in pairs]
        deltas = [abs(a["global_cm"] - b["global_cm"]) for a, b in pairs]
        repeats[path] = dict(mean_global_cm=mean(scores[path]), max_repeat_diff_cm=max(deltas),
                             mean_repeat_diff_cm=mean(deltas), count=len(pairs) * 2,
                             finished=sum(v["completion"] == 100 and v["fall"] == 0 for pair in pairs for v in pair),
                             strict=sum(v["success"] == 100 for pair in pairs for v in pair))
    diffs = [a - b for a, b in zip(scores["fast"], scores["normal"], strict=True)]
    return dict(paths=repeats, diff_cm=diffs, max_abs_diff_cm=max(map(abs, diffs)),
                mean_abs_diff_cm=mean(map(abs, diffs)))


def frozen_scores():
    manifest = (ROOT / "v8/artifacts.sha256").read_text().splitlines()
    hashes = {line[66:]: line[:64] for line in manifest}
    inputs = [checked_seed(s, hashes) for s in SEEDS]
    by_source = {key: summarize([row[key] for row in inputs]) for key in SOURCES}
    all_policies = summarize([item for row in inputs for item in row.values()])
    all_policies.pop("diff_cm")
    # The primary unit is still one training seed, not 7 policies or 28 visits.
    delta = [mean(result["diff_cm"][i] for result in by_source.values()) for i in range(len(SEEDS))]
    all_policies["fast_minus_normal"] = contrast(delta)
    common = {}
    for key in ("paired_original", "paired_v7", "confirm_original", "confirm_v7", "confirm_stock"):
        trial = key.split("_")[0] + "_v8"
        diff = [mean(a["global_cm"] - b["global_cm"]
                     for a, b in zip(r[trial]["normal"], r[key]["normal"], strict=True)) for r in inputs]
        common[key] = contrast(diff)
    return dict(by_source=by_source, all_policies=all_policies, v8_policy_minus_reference_on_normal=common)
