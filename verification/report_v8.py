"""Embed the reviewed subset of the v8 summary in the offline HTML report."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MARKER = '<script type="application/json" id="receipts">'


def subset(report):
    data = {"profiles": {}}
    for key in ("paired", "confirmation"):
        run = report[key]
        seeds = {seed: {version: round(stats["global_cm"], 4) for version, stats in row.items()}
                 for seed, row in run["by_seed"].items()}
        data[key] = dict(rows=seeds, stats=run["series"], compare=run["comparisons"])
    for key, profile in report["profiles"].items():
        s = profile["stages_s"]
        data["profiles"][key] = [
            s["_imagination_policy_and_critic_update"], profile["physics_s"],
            profile["solver_phases_s"]["solve"], s["_calibrate_wm_on_target"],
        ]
    return data


def html(report):
    source = (ROOT / "report_v8.html").read_text()
    prefix, tail = source.split(MARKER)
    _, suffix = tail.split("</script>", 1)
    numbers = json.dumps(subset(report), separators=(",", ":"), sort_keys=True, allow_nan=False)
    return prefix + MARKER + numbers + "</script>" + suffix


if __name__ == "__main__":
    report = json.loads((ROOT / "results/v8/summary.json").read_bytes())
    print(html(report), end="")
