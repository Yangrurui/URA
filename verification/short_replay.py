"""Hold the 240 real N1 simulator transitions fixed while toggling short-window diagnostics."""

import json
import sys
from contextlib import closing
from pathlib import Path

import torch

from scripts import run_step3_unseen_policy as n1


def train(env, buf, ckpt, diagnose):
    torch.manual_seed(92)
    wav = n1.WAVTransformer.from_checkpoint(ckpt, env.device)
    m = env.morph
    world = list(wav.context_parameters()) + list(wav.world_model_parameters())
    opt = torch.optim.AdamW(world, lr=4.8e-5, weight_decay=1e-4)
    actor = torch.optim.AdamW(wav.action_parameters(), lr=4.8e-5)
    critic = torch.optim.AdamW(wav.value_parameters(), lr=4.8e-5)
    scores = []

    def evaluate():
        if not diagnose:
            return
        cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
        metrics = n1._eval_target_wm_nse(wav, buf, m.kappa, m.slot_mask, m.length_scale)
        assert torch.equal(cpu, torch.get_rng_state()) and torch.equal(cuda, torch.cuda.get_rng_state())
        assert metrics["target_nse_32"] is None and metrics["target_nse_8"] is not None
        scores.append(metrics)

    evaluate()
    wav.set_role_trainable(True, True, False, False, False)
    n1._calibrate_wm_on_target(wav, opt, buf, m.kappa, m.slot_mask, m.length_scale, 3, 64, 8, 1.0, True)
    evaluate()
    n1.imagination_update_ura_actor(wav, actor, critic, buf, env, num_steps=3)
    return wav.state_dict(), scores


if __name__ == "__main__":
    checkpoint = torch.load(sys.argv[1], map_location="cuda:0", weights_only=False)
    torch.manual_seed(42)
    with closing(n1.UnseenTargetEnv("fourier_n1", 10, nominal=True, packed=True)) as target:
        policy = n1.WAVTransformer.from_checkpoint(checkpoint, target.device)
        data = n1.TargetEpisodeBuffer()
        n1.collect_unseen_rollouts(target, data, policy, step_budget=240, expl_noise=0.03, pd_mix_frac=0.2)
        assert data.transition_count == 240
        baseline, _ = train(target, data, checkpoint, False)
        candidate, evaluations = train(target, data, checkpoint, True)
    torch.testing.assert_close(baseline, candidate, rtol=0, atol=0)
    result = dict(identical=len(baseline), transitions=data.transition_count, diagnostics=evaluations)
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2, allow_nan=False))
