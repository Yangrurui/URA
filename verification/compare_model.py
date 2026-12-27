"""Compare the same 30k weights and deterministic observations through two WAV implementations."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

from benchmark import CHECKPOINT, replay
from ura.interfaces import WAVState, history_groups, integrate_state
from ura.model import wav_transformer as live
from ura.zoo.registry import build_zoo_morphology


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("original_wav", path / "ura/model/wav_transformer.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def errors(a, b):
    return {name: (v.float() - b[name].float()).abs().max().item() for name, v in a.items()}


def run(wav, window, morph, ref, bf16):
    q = window["state_0"].requires_grad_(True)
    state = WAVState.unpack_vector(q)
    obs = window["obs_hist"]
    history = window["act_hist"]
    kappa = morph.kappa.expand(len(obs), -1)
    results = {}
    for j, act in enumerate(window["action_fut"].unbind(1)):
        h1, h2 = history_groups(obs, history)
        base = state.base_state_token(morph.length_scale)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            if j == 0:
                results["actor"] = wav.forward_actor(kappa, h2, ref).detach()
            out = wav.forward_wm_step(kappa, h1, h2, base, act)
        if j == 0:
            results.update(delta=out["delta"].detach(), context=out["h_old_pooled"].detach())
        state = integrate_state(state, out["delta"].float(), morph.slot_mask)
        obs = torch.cat((obs[:, 1:], state.proprio_obs()[:, None]), 1)
        history = torch.cat((history[:, 1:], act[:, None]), 1)
        if j in (0, 7, 31):
            results[f"step{j + 1}"] = state.pack_vector().detach()
    loss = state.q.square().mean()
    (results["obs_gradient"],) = torch.autograd.grad(loss, q)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    old = load_baseline(args.baseline)
    buf = replay(args.replay)
    ck = torch.load(CHECKPOINT, map_location="cuda", weights_only=False)
    models = []
    for module in (old, live):
        model = module.WAVTransformer(module.WAVConfig(**ck["wav_cfg"])).cuda().eval()
        model.load_state_dict(ck["state_dict"], strict=True)
        models.append(model)
    result = {}
    for robot in ("fourier_n1", "adam_v2"):
        morph = build_zoo_morphology(robot, device="cuda:0")
        torch.manual_seed(2)
        window = buf.sample_wm_windows(64, 32)
        ref = torch.randn(64, 6, 158, device="cuda")
        for fp in (False, True):
            a, b = [run(w, window, morph, ref, fp) for w in models]
            result[robot + ("_bf16" if fp else "_fp32")] = errors(a, b)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
