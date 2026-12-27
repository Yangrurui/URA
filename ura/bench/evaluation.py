"""Episode accounting shared by baseline, adapted, and unseen-robot evaluation."""

from __future__ import annotations

import torch

from .metrics import aggregate_suite_metrics, compute_episode_metrics


class Evaluation:
    """Record pre-step snapshots. Score the alive prefix of each clip in one FK pass."""

    def __init__(self, names, lengths, device):
        self.names = names
        self.lengths = lengths
        if not lengths or min(lengths) < 2 or len(names) != len(lengths):
            raise ValueError("Each evaluation clip needs a name and at least two frames")
        self.steps = torch.as_tensor(lengths, device=device) - 1
        self.max_steps = max(lengths) - 1
        self.active = torch.ones_like(self.steps, dtype=torch.bool)
        self.fell = torch.zeros_like(self.active)
        self.snapshots = []

    def record(self, pose, fell):
        self.snapshots.append((*pose, self.active))
        self.fell |= fell & self.active
        self.active = self.active & ~fell & (len(self.snapshots) < self.steps)
        return not self.active.any()

    def score(self, label, fk, morph, reference, root_quat):
        pos, quat, q, frame, alive = (torch.stack(col) for col in zip(*self.snapshots))
        bp, _, _ = fk(pos, quat, q)
        columns = (bp, reference.positions[frame], quat, root_quat[frame], q, reference.joints[frame], alive)
        columns = tuple(x.cpu() for x in columns)
        mask = morph.slot_mask.cpu()
        falls = self.fell.tolist()
        episodes = [
            compute_episode_metrics(
                name,
                label,
                *(x[:, i] for x in columns),
                falls[i],
                morph.length_scale,
                mask,
                self.lengths[i] - 1,
            )
            for i, name in enumerate(self.names)
        ]
        return aggregate_suite_metrics(label, episodes)


@torch.no_grad()
def trace_blackbox(env, policy, action_space):
    """Use only policy-visible inputs for control. Motion capture is consumed by the scorer."""
    indices = torch.arange(env.num_clips, device=env.device)
    out = env.reset(clip_indices=indices)
    lengths = [env.get_reference_clip_length(i) for i in range(env.num_clips)]
    trace = Evaluation([x.clip_id for x in env.clips], lengths, env.device)
    pm = out.pm_obs[:, None].expand(-1, 10, -1)
    for _ in range(trace.max_steps):
        pose = env.evaluation_pose(out)
        action = policy(pm, out)
        out = env.step(action, action_space=action_space)
        if trace.record(pose, out.fell):
            break
        pm = torch.cat((pm[:, 1:], out.pm_obs[:, None]), 1)
    return trace


def evaluate_blackbox(env, label, policy, action_space):
    trace = trace_blackbox(env, policy, action_space)
    return trace.score(label, env.fk, env.morph, env.reference, env.reference.quaternions[:, 0])
