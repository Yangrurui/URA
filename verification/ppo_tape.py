"""Use one set of simulated interactions and random draws to isolate PPO update drift."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch

from ura.bench import baselines
from ura.bench.clips import get_suite_clips
from ura.bench.mismatch_env import load_partymimic_policy


def train(mode, tape, out):
    out.mkdir()
    if mode == "record":
        tape.mkdir()
    collect = baselines.collect_blackbox_rollouts

    def rollouts(**kwargs):
        path = tape / f"{kwargs['seed']}.pt"
        if mode == "record":
            batch = collect(**kwargs)
            torch.save((batch, torch.get_rng_state(), torch.cuda.get_rng_state()), path)
            return batch
        batch, cpu, gpu = torch.load(path, weights_only=True, map_location="cpu")
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(gpu)
        return batch

    policy, _ = load_partymimic_policy()
    dance = [c for c in get_suite_clips("all_20") if c.clip_id == "dance1_subj2_peak20s"]
    with patch.object(baselines, "collect_blackbox_rollouts", rollouts):
        actor, history, steps = baselines.train_model_free_4min_ppo(
            policy, dance, "suite_a_worn", num_rounds=6, seed=42, estimator_mode="clean", bc_weight=0.0
        )
    assert steps == 12000 and len(history) == 6
    summary = dict(source=baselines.__file__, steps=steps, history=history)
    (out / "history.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    torch.save(actor.state_dict(), out / "policy.pt")


def compare(left, right):
    a, b = (torch.load(root / "policy.pt", weights_only=True, map_location="cpu") for root in (left, right))
    assert a.keys() == b.keys()
    delta = {k: float((a[k].double() - b[k]).abs().max()) for k in a}
    print(json.dumps(dict(identical=sum(v == 0 for v in delta.values()), total=len(a), maximum=delta), indent=2))


if __name__ == "__main__":
    mode, left, right = sys.argv[1:]
    if mode == "compare":
        compare(Path(left), Path(right))
    elif mode in ("record", "replay"):
        train(mode, Path(left), Path(right))
    else:
        raise ValueError(mode)
