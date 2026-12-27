"""Run against each source tree with the same serialized 4-minute Fourier N1 replay and 30k weights."""

import argparse
import json
import statistics
import time
from types import SimpleNamespace
from pathlib import Path

import torch

import ura
from ura.adapt.ura_adapt import TargetEpisodeBuffer, _eval_target_wm_nse
from ura.interfaces import WAVState
from ura.model import WAVConfig, WAVTransformer
from ura.zoo.registry import build_zoo_fk, build_zoo_morphology

DATA = Path("/root/autodl-tmp/URA-repro-data/phase5_1a_scale30k")
CHECKPOINT = DATA / "run_20k_to_30k/ckpt_30000.pt"


def replay(path):
    if not path.is_file():
        from scripts.run_unseen_wm_eval import collect_zoo_buf, ZooRobotPretrainEnv

        env = ZooRobotPretrainEnv(
            "fourier_n1",
            16,
            device="cuda:0",
            max_lafan_clips=16,
            randomize_nominal_spec=False,
            log_normal_noise_std=0,
            seed=42,
        )
        try:
            buf = collect_zoo_buf(env, 12000)
            torch.save(buf.episodes, path)
        finally:
            env.close()
    episodes = torch.load(path, map_location="cuda:0", weights_only=True)
    buf = TargetEpisodeBuffer(device="cuda:0")
    for ep in episodes:
        buf.add_episode(
            *(
                ep[key]
                for key in ("state_vec", "obs", "base_state", "a_prev", "action", "pm_obs", "frame_idx", "clip_id")
            )
        )
    return buf


def measure(fn, n=10):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(n):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        values.append((time.perf_counter() - start) * 1000)
    return dict(median_ms=statistics.median(values), samples_ms=values)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("replay", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--fixed-window", type=Path)
    args = p.parse_args()
    torch.manual_seed(42)
    buf = replay(args.replay)
    torch.manual_seed(42)
    m = build_zoo_morphology("fourier_n1", device="cuda:0")
    fk = build_zoo_fk("fourier_n1", device="cuda:0")
    ck = torch.load(CHECKPOINT, map_location="cuda:0", weights_only=False)
    wav = WAVTransformer(WAVConfig(**ck["wav_cfg"])).cuda()
    wav.load_state_dict(ck["state_dict"], strict=True)
    results = dict(
        source=ura.__file__,
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        replay_rows=buf.total_steps,
        episodes=len(buf.episodes),
        checkpoint=ck["upd"],
    )
    frames = torch.cat([e["state_vec"] for e in buf.episodes])[:4096].view(32, 128, 75)
    state = WAVState.unpack_vector(frames.flatten(0, 1))
    inputs = m.kappa.expand(16, -1), torch.randn(16, 10, 99, device="cuda"), torch.randn(16, 6, 158, device="cuda")

    calls = {
        "delta_stats": lambda: buf.compute_delta_stats(m.slot_mask),
        "sample_64x8": lambda: buf.sample_wm_windows(64, 8),
        "sample_128x32": lambda: buf.sample_wm_windows(128, 32),
        "imag_starts_32": lambda: buf.sample_imag_starts(32),
        "fk_4096": lambda: fk.forward_state_with_vel(state),
        "actor_16": lambda: wav.forward_actor(*inputs),
        "nse_128x32": lambda: _eval_target_wm_nse(wav, buf, m.kappa, m.slot_mask, m.length_scale, batch_size=128),
    }
    with torch.no_grad():
        # A single cold call includes building the flattened replay cache.
        torch.cuda.synchronize()
        start = time.perf_counter()
        calls["delta_stats"]()
        torch.cuda.synchronize()
        results["first_delta_ms"] = (time.perf_counter() - start) * 1000
        for name, fn in calls.items():
            results[name] = measure(fn, 7 if name == "nse_128x32" else 15)
            print(name, results[name]["median_ms"], flush=True)
        if args.fixed_window:
            torch.manual_seed(0)
            if not args.fixed_window.exists():
                torch.save(buf.sample_wm_windows(128, 32), args.fixed_window)
            batch = torch.load(args.fixed_window, weights_only=True, map_location="cuda")
            fixed = SimpleNamespace(sample_wm_windows=lambda **kw: batch)
            results["fixed_scores"] = _eval_target_wm_nse(wav, fixed, m.kappa, m.slot_mask, m.length_scale, batch_size=128)
            results["minimal_33_row_episodes"] = sum(len(ep["state_vec"]) == 33 for ep in buf.episodes)
        torch.manual_seed(0)
        torch.save(
            {
                "delta": calls["delta_stats"](),
                "fk": calls["fk_4096"](),
                "actor": calls["actor_16"](),
                "nse": calls["nse_128x32"](),
            },
            args.output.with_suffix(".pt"),
        )
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
