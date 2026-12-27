"""Real multi-process Gloo collectives, including asymmetric failure cases."""

from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from ura.train.pretrain_wav import _all_ready, _calibrate_delta_stats, _sync_clipped_grads


def _assert_gradient_consensus(rank):
    params = [torch.nn.Parameter(torch.ones(size)) for size in (2, 3)]
    for failure in (None, "missing", "nan", "none"):
        for p in params:
            p.grad = torch.full_like(p, float(rank + 1))
        if failure == "missing":
            params[rank].grad = None
        if failure == "nan" and rank == 0:
            params[0].grad[0] = torch.nan
        if failure == "none" and rank == 1:
            for p in params:
                p.grad = None
        norm = _sync_clipped_grads(iter(params), 100.0, 2)
        if failure is None:
            assert all((p.grad == 1.5).all() for p in params)
        else:
            assert norm != norm
            assert all(p.grad is None or not p.grad.any() for p in params)


def _exercise_rank(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        assert _all_ready(True, "cpu", 2)
        assert not _all_ready(rank == 0, "cpu", 2)
        _assert_gradient_consensus(rank)
        states = torch.zeros(4, 51, 75)
        states[..., 65] = 1
        states[:, -1, 0] = 2 * rank - 1
        buf = SimpleNamespace(device="cpu", sample_windows=lambda **kw: {"state_vec": states})
        wav = SimpleNamespace(delta_mean=torch.zeros(74), delta_std=torch.zeros(74))
        _calibrate_delta_stats(wav, buf, torch.ones(31), 2, num_samples=4)
        assert wav.delta_mean[0] == 0 and wav.delta_std[0] == 1
        buf.sample_windows = lambda **kw: None if rank else {"state_vec": states}
        try:
            _calibrate_delta_stats(wav, buf, torch.ones(31), 2, num_samples=4)
        except ValueError:
            return
        raise AssertionError("all ranks must reject insufficient calibration data")
    finally:
        dist.destroy_process_group()


def test_two_ranks_agree_on_missing_samples_bad_gradients_and_moments(tmp_path):
    mp.spawn(_exercise_rank, args=((tmp_path / "dist").as_uri(),), nprocs=2)
