"""Attribute Kineto GPU work once per kernel. Distinguish traced durations from wall time."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def annotate(events):
    """Associate each External id with the innermost annotation, using autograd sequence IDs on backward."""
    spans = [e for e in events if e.get("cat") in {"user_annotation", "cpu_op"}]
    stacks = defaultdict(list)
    owners = {}
    sequences = {}
    for e in sorted(spans, key=lambda s: (s["ts"], -s["dur"])):
        stack = stacks[e["tid"]]
        while stack and stack[-1][0] <= e["ts"]:
            stack.pop()
        args, name = e["args"], e["name"]
        scope = stack[-1][1] if stack else "other"
        seq = args.get("Sequence number", -1)
        if name.startswith("ura/"):
            scope = name[4:]
        elif name.startswith("autograd::engine::evaluate_function:"):
            scope = "grad/" + sequences.get(seq, "other")
        elif seq >= 0 and not scope.startswith("grad/"):
            sequences[seq] = scope
        owners[args.get("External id")] = (scope, name)
        stack.append((e["ts"] + e["dur"], scope))
    owners.pop(None, None)
    return owners


def family(name):
    key = name.lower()
    # Fused attention kernels can name CUTLASS template types in their
    # demangled arguments. Match the operation before the backend library.
    for label, pattern in (
        ("attention", ("fmha", "attention", "flash_")),
        ("split_k", ("splitkreduce",)),
        ("copy/cast", ("copy_kernel", "copy_device", "copy_internal")),
        ("gemm", ("gemm", "cutlass", "cublas", "gemv")),
        ("reduce", ("reduce_", "reduction", "scan_")),
        ("cat", ("catarray", "cat_array", "catnarrow")),
        ("index", ("index_elementwise", "index_kernel", "index_select", "scatter", "gather")),
        ("pointwise", ("elementwise", "pointwise")),
    ):
        if any(p in key for p in pattern):
            return label
    return key if key in {"rms", "gate", "heads", "rotate", "rotations"} else "other"


def breakdown(events, key, limit=None):
    count, duration = Counter(), Counter()
    for event in events:
        group = key(event)
        count[group] += 1
        duration[group] += event["dur"]
    return {name: dict(n=count[name], ms=round(t / 1000, 4)) for name, t in duration.most_common(limit)}


def interval_stats(events):
    start, end = events[0]["ts"], events[0]["ts"]
    active = 0
    for e in events:
        finish = e["ts"] + e["dur"]
        active += max(0, finish - max(end, e["ts"]))
        end = max(end, finish)
    return dict(span_ms=(end - start) / 1000, occupied_ms=active / 1000, gaps_ms=(end - start - active) / 1000)


def summarize(events):
    work = sorted((e for e in events if e.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"}), key=lambda e: e["ts"])
    kernels = [e for e in work if e["cat"] == "kernel"]
    if not kernels:
        raise ValueError("No GPU kernels in trace. Check CUPTI support.")
    owners = annotate(events)

    def owner(event):
        return owners.get(event["args"].get("External id"), ("unmapped", "unmapped"))

    durations = [e["dur"] for e in kernels]
    small = [us for us in durations if us < 2]
    return dict(
        intervals=interval_stats(work),
        kernels=len(kernels), median_us=median(durations), kernel_ms=sum(durations) / 1000,
        under_2us=dict(n=len(small), ms=sum(small) / 1000),
        families=breakdown(kernels, lambda e: family(e["name"])),
        scopes=breakdown(kernels, lambda e: owner(e)[0]),
        operators=breakdown(kernels, lambda e: owner(e)[1], 35),
        transfers=breakdown([e for e in work if e["cat"] != "kernel"], lambda e: e["name"]),
        runtime=breakdown([e for e in events if e.get("cat") == "cuda_runtime"], lambda e: e["name"]),
        top_kernels=breakdown(kernels, lambda e: e["name"], 25),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    for file in sorted(args.directory.glob("*.trace.json")):
        summary = summarize(json.loads(file.read_bytes())["traceEvents"])
        path = file.with_suffix("").with_suffix(".operators.json")
        path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print(path.name, summary["kernels"], summary["median_us"], summary["scopes"], flush=True)


if __name__ == "__main__":
    main()
