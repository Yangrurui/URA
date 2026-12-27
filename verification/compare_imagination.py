"""Compare one 32-step update on actual replay inputs, including every actor and state gradient."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from ura.adapt import ura_adapt as adapt
from ura.model import imagination
from ura.model import wav_transformer


def import_copy(directory, filename):
    name = "ura.model.baseline_" + filename
    spec = importlib.util.spec_from_file_location(name, directory / "ura/model" / (filename + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def inputs(args, cfg):
    if args.reference.exists():
        morph, reference, columns = torch.load(args.reference, weights_only=False, map_location=cfg.device)
    else:
        clips = [s for s in adapt.get_suite_clips("all_20") if s.clip_id == cfg.specialist_clip_id]
        target = adapt.BlackBoxTargetEnv(clips, cfg.suite, 2, device=cfg.device)
        morph, reference = target.morph, target.reference
        columns = target.get_reference_frames(torch.arange(len(reference.joints), device=cfg.device))
        torch.save((morph, reference, columns), args.reference)
    env = SimpleNamespace(morph=morph, reference=reference,
                          get_reference_frames=lambda f: {k: v[f] for k, v in columns.items()})
    fk = adapt.DifferentiableFK(morph, device=cfg.device)
    bridge = adapt.PartyMimicExternalBridge(ckpt_path=cfg.pm_ckpt, morph=morph, device=cfg.device)
    buf = adapt.TargetEpisodeBuffer(cfg.device)
    record = torch.load(args.tape, weights_only=True, map_location="cpu")
    fields = ("state_vec", "obs", "base_state", "a_prev", "action", "pm_obs", "frame_idx", "clip_id")
    for episode in record["episodes"]:
        buf.add_episode(*(episode[k] for k in fields))
    torch.manual_seed(args.seed)
    return env, fk, bridge, buf.sample_imag_starts(cfg.imag_batch_size)


def update(code, model, cfg, data, seed):
    env, fk, bridge, batch = data
    kwargs = {}
    if code is imagination:
        model.prepare_frozen_context()
        if adapt._bf16.prepare(model):
            kwargs["motion"] = code.encode_pm_motion(env, bridge, cfg.imag_batch_size)
    model.requires_grad_(False)
    bridge.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    states, fields = [], {}
    integrate = code.integrate_state

    def observe(*args):
        state = integrate(*args)
        for x in vars(state).values():
            x.retain_grad()
        states.append(state)
        return state

    reward = adapt.RewardConfig(sigma_pos=cfg.sigma_pos, sigma_rot=cfg.sigma_rot)
    with patch.object(code, "integrate_state", observe):
        obj, bc, critic = code.imagine(model, env, fk, batch, cfg, reward, bridge, **kwargs)
    loss = -obj.mean() / obj.abs().mean().detach().clamp(min=1.0) + cfg.alpha_bc * bc
    loss.backward()
    fields.update(objective=obj.detach(), bc=bc.detach(), target=critic[1])
    for key in vars(states[0]):
        xs = [getattr(s, key) for s in states]
        fields[key] = torch.stack(xs).detach()
        fields["grad_" + key] = torch.stack([x.grad for x in xs])
    for key, p in bridge.named_parameters():
        if p.requires_grad:
            fields[key] = p.grad
    fields["rng"] = torch.cuda.get_rng_state()
    return fields


def main():
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("tape", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--horizon", type=int, default=32)
    args = p.parse_args()
    cfg = adapt.AdaptConfig(**json.loads(args.report.read_text())["config"])
    cfg.imag_horizon = args.horizon
    data = inputs(args, cfg)
    ck = torch.load(cfg.wav_ckpt, map_location=cfg.device, weights_only=False)
    old = import_copy(args.baseline, "imagination")
    old_model = import_copy(args.baseline, "wav_transformer")
    left, right = [
        update(code, module.WAVTransformer.from_checkpoint(ck, cfg.device), cfg, data, args.seed)
        for code, module in ((old, old_model), (imagination, wav_transformer))
    ]
    if left.keys() != right.keys():
        raise ValueError("Mismatched trace fields")
    mismatches = {}
    for name, x in left.items():
        if not torch.equal(x, right[name]):
            diff = (x.double() - right[name].double()).abs()
            indices = diff.nonzero()
            mismatches[name] = dict(count=len(indices), max=diff.max().item(), last=indices[-1].tolist())
    print(json.dumps(dict(fields=len(left), mismatches=mismatches), allow_nan=False))
    raise SystemExit(int(bool(mismatches)))


if __name__ == "__main__":
    main()
