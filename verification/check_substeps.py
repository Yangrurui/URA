"""Compare whole substeps at the same state, isolating Warp repeat variability."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
import warp as wp
from mujoco_warp._src import forward

from check_solve import ordered_changes
from compare_rows import row_differences

from ura.bench import _small_step
from ura.bench.clips import get_suite_clips
from ura.bench.mismatch_env import BlackBoxTargetEnv


def columns(d):
    # These are all assembled before the Newton loop, or depend on step count alone.
    direct = ("M", "qfrc_bias", "qfrc_smooth", "qfrc_actuator", "qfrc_passive", "actuator_force",
              "cdof_dot", "time", "nefc", "overflow")
    fields = {key: getattr(d, key) for key in direct}
    fields.update(ma=d.efc.Ma, acc=d.qacc, vel=d.qvel, pos=d.qpos, niter=d.solver_niter,
                  constraint=d.qfrc_constraint, warm=d.qacc_warmstart)
    return direct, {k: wp.to_torch(x).reshape(d.nworld, -1) for k, x in fields.items()}


def active_rows(d):
    """Pyramidal Newton reads these fields. Contact IDs can change with allocation order."""
    e = d.efc
    j = wp.to_torch(e.J)[..., :31]
    params = torch.stack([wp.to_torch(x) for x in (e.type, e.D, e.aref, e.frictionloss)], -1)
    rows = torch.cat((j, params), -1)
    valid = torch.arange(d.njmax, device=j.device) < wp.to_torch(d.nefc)[:, None]
    return torch.where(valid[..., None], rows, 0.0).flatten(1)


def instrument(samples, inspect_rows):
    candidate = _small_step.AdamStep.step

    def observe(step):
        d = step.d
        # IMPLICITFAST, no activations or history. Ctrl and applied wrenches
        # are inputs, and the remaining buffers are rebuilt by forward().
        inputs = [wp.to_torch(x) for x in (d.qpos, d.qvel, d.qacc, d.qacc_warmstart, d.time)]
        saved = [x.clone() for x in inputs]
        _, fields = columns(d)

        def sample():
            values = list(fields.values())
            if inspect_rows:
                values.append(active_rows(d))
            return torch.cat(values, dim=1)

        results = []
        for _ in range(2):
            forward.step(step.m, d)
            results.append(sample())
            for x, old in zip(inputs, saved, strict=True):
                x.copy_(old)
        candidate(step)
        samples.append(torch.stack([*results, sample()]))

    return patch.object(_small_step.AdamStep, "step", observe)


def summarize(data, d, inspect_rows):
    exact, fields = columns(d)
    sizes = [x.shape[-1] for x in fields.values()]
    chunks = data[..., :sum(sizes)].split(sizes, dim=-1)
    rows = dict(zip(fields, chunks, strict=True))
    assert torch.isfinite(data).all() and torch.equal(rows["acc"], rows["warm"])
    assert rows["overflow"].count_nonzero().item() == 0
    counts, assembly = {}, {}
    for branch, name in enumerate(("repeat", "candidate"), 1):
        delta = {k: (x[:, 0] - x[:, branch]).abs().amax(-1) for k, x in rows.items()}
        assert all(not delta[k].count_nonzero() for k in exact), {
            k: float(delta[k].max()) for k in exact if delta[k].count_nonzero()}
        # A matching Ma fixes the entire input to the implicit solve.
        match = delta["ma"] == 0
        assert match.any() and not delta["vel"][match].any() and not delta["pos"][match].any()
        counts[name] = {k: dict(different=int(x.count_nonzero()), max_abs=x.max().item(),
                                rms=x.square().mean().sqrt().item())
                        for k, x in delta.items() if k not in exact}
        if inspect_rows:
            obs = data[..., sum(sizes):]
            assembly[name] = row_differences(obs[:, 0], obs[:, branch], delta)
    report = dict(exact_fields=exact, differences=counts, max_constraints=int(rows["nefc"].max()))
    if inspect_rows:
        report["assembly"] = assembly
    return report


@torch.no_grad()
def run(width, profile, steps, ordered, inspect_rows):
    torch.manual_seed(47)
    clips = [x for x in get_suite_clips("all_20") if x.clip_id == "dance1_subj2_peak20s"]
    env = BlackBoxTargetEnv(clips, profile, width)
    env.reset()
    d = env._sim_env.sim.wp_data
    samples, history = [], []
    qforce, wrench = wp.to_torch(d.qfrc_applied), wp.to_torch(d.xfrc_applied)
    with instrument(samples, inspect_rows), ordered_changes(ordered, env):
        for i in range(steps + 3):
            if i % 53 == 52:
                env.reset()
            if i % 5:
                qforce.zero_()
                wrench.zero_()
            else:
                qforce.normal_(std=2)
                wrench.normal_(std=0.3)
            env.step(torch.randn(width, 25, device=env.device) * (1.5 if i % 23 == 0 else 0.4))
            if i >= 3:
                assert len(samples) == 4
                history.append(torch.stack(samples))
    assert env._dynamics is not None
    return dict(width=width, profile=profile, solves=steps * 4 * width, steps=steps,
                **summarize(torch.cat(history), d, inspect_rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--ordered", action="store_true")
    parser.add_argument("--inspect-rows", action="store_true")
    args = parser.parse_args()
    out = [run(w, p, args.steps, args.ordered, args.inspect_rows)
           for w, p in ((1, "suite_b_aged"), (2, "suite_a_worn"))]
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print("Compared", sum(x["solves"] for x in out), "one-step triples")
