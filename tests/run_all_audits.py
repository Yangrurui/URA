"""Master audit runner for URA reproduction (enforces GPU 4 isolation)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import audit_1_privilege_leak
import audit_2_wav_math
import audit_3_fk_and_bridge
import audit_4_metrics_and_mismatch
import audit_5_experiments


STAGES = {
    "1": audit_1_privilege_leak.run,
    "2": audit_2_wav_math.run,
    "3": audit_3_fk_and_bridge.run,
    "4": audit_4_metrics_and_mismatch.run,
    "5": audit_5_experiments.run,
}


def main():
    parser = argparse.ArgumentParser(description="Run independent URA verification audits (GPU 4 only).")
    parser.add_argument("--stage", default="all", help="Comma-separated stages (1,2,3,4,5) or all")
    parser.add_argument("--json-out", default="", help="Optional path to save JSON summary")
    args = parser.parse_args()

    keys = list(STAGES.keys()) if args.stage == "all" else [s.strip() for s in args.stage.split(",") if s.strip()]
    summaries = []
    total_fail = 0
    for k in keys:
        res = STAGES[k]()
        summaries.append(res)
        total_fail += res["counts"]["FAIL"]

    print("\n================ AUDIT SUMMARY ================")
    for s in summaries:
        c = s["counts"]
        print(f"  {s['audit']}: PASS={c['PASS']} FAIL={c['FAIL']} SKIP={c['SKIP']}")
    print("===============================================")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")

    sys.exit(1 if total_fail > 0 else 0)


if __name__ == "__main__":
    main()
