"""Reconcile each published Phase 4 cell against the correct run, clip, variant and round."""


def endpoint_pair(report):
    rounds = report["rounds"]
    expected = report.get("config", {}).get("num_rounds", len(rounds))
    if not rounds or [record["round"] for record in rounds] != list(range(1, expected + 1)):
        raise ValueError("Incomplete or out-of-order adaptation rounds")
    before = rounds[0]["wm_before"]["target_nse_32"]
    after = rounds[-1]["wm_after"]["target_nse_32"]
    return f"{before:.4f} → {after:.4f}"


def _cells(md, section):
    lines = md.split("### " + section + " ", 1)[1].split("\n### ", 1)[0].split("\n## ", 1)[0]
    for line in lines.splitlines():
        if line.startswith("|"):
            yield [s.replace("*", "").replace("`", "").strip() for s in line.strip("|").split("|")]


def check_report_rows(md, report, clip, variant):
    aft = report["after"][clip]
    numbers = (f"{aft['mpjpe_cm']:.2f}", f"{aft['g_mpjpe_cm']:.2f}", f"{aft['joint_mae_rad']:.4f}")
    full = variant in ("ura_single", "ura_cross")
    label = f"URA (wav_{variant.removeprefix('ura_')})" if full else f"Ablation: {variant}"
    rows = []
    if full:
        dance = None
        for row in _cells(md, "1.2"):
            dance = row[0].split()[0] if row[0] else dance
            if dance == clip and row[1] == label:
                rows.append(row[4:8])
    if clip == "dance1_subj2_peak20s":
        expected = label + " (Full)" if full else label
        rows.extend(row[3:7] for row in _cells(md, "1.3") if row[0] == expected)
    if len(rows) != int(full) + int(clip == "dance1_subj2_peak20s") or not rows:
        raise ValueError(f"Missing or ambiguous result for {clip}/{variant}")
    for row in rows:
        if tuple(s.split()[0] for s in row[:3]) != numbers or row[3] != endpoint_pair(report):
            raise ValueError(f"{clip}/{variant} expected {numbers} and {endpoint_pair(report)}, got {row}")
