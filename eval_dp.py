"""Reference: evaluate the pretrained LeRobot Diffusion Policy (lerobot/diffusion_pusht) on the same 50 PushT
start states as eval.py, and append one row to results.csv in the same format.

Runs in the separate env (.env_lerobot: torch 2.6 + lerobot 0.4.4); see run_dp.qsub.
The rollout mirrors lerobot's own lerobot_eval.py loop (preprocess_observation -> preprocessor -> select_action
-> postprocessor). The pretrained model uses 2 observation frames, a 16-step horizon and executes 8 actions per
call, with 100 DDPM denoising steps, so it is a reference point and not a controlled comparison to our models.
"""
import argparse, csv, fcntl, json, os, time
import numpy as np
import torch
import gymnasium as gym
import gym_pusht  # noqa: F401

from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.envs.utils import preprocess_observation

p = argparse.ArgumentParser()
p.add_argument("--repo", default="lerobot/diffusion_pusht")
p.add_argument("--episodes", type=int, default=50)
p.add_argument("--seed0", type=int, default=100_000, help="episode i uses env seed seed0 + i (same as eval.py)")
p.add_argument("--results", default="results.csv")
p.add_argument("--episodes_dir", default="results/episodes")
args = p.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
policy = DiffusionPolicy.from_pretrained(args.repo).to(dev).eval()
policy.config.device = str(dev)
pre, post = make_pre_post_processors(policy.config, pretrained_path=args.repo,
                                     preprocessor_overrides={"device_processor": {"device": str(dev)}})
cfg = policy.config
print(f"{args.repo}: n_obs_steps={cfg.n_obs_steps} horizon={cfg.horizon} n_action_steps={cfg.n_action_steps} "
      f"inference_steps={cfg.num_inference_steps or cfg.num_train_timesteps} device={dev}", flush=True)

# time every network call (= one full denoising loop producing a chunk), GPU-synced
call_ms = []
_orig = policy.predict_action_chunk


def timed_predict(*a, **kw):
    if dev.type == "cuda": torch.cuda.synchronize()
    t = time.perf_counter()
    out = _orig(*a, **kw)
    if dev.type == "cuda": torch.cuda.synchronize()
    call_ms.append((time.perf_counter() - t) * 1e3)
    return out


policy.predict_action_chunk = timed_predict

env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos")


def to_policy(obs):
    o = preprocess_observation({k: np.asarray(v)[None] for k, v in obs.items()})   # adds batch dim like a vec env
    return pre(o)


# warm-up on a throwaway episode (not counted)
obs, _ = env.reset(seed=0); policy.reset()
with torch.inference_mode():
    for _ in range(2 * cfg.n_action_steps): post(policy.select_action(to_policy(obs)))
call_ms.clear()

succ, final_cov, max_cov, calls, ep_len = [], [], [], [], []
for ep in range(args.episodes):
    seed = args.seed0 + ep
    torch.manual_seed(seed); np.random.seed(seed)          # diffusion sampling noise is seeded per episode
    obs, info = env.reset(seed=seed); policy.reset()
    n0 = len(call_ms); best, t, done = 0.0, 0, False
    while not done:
        with torch.inference_mode():
            a = post(policy.select_action(to_policy(obs)))
        obs, r, term, trunc, info = env.step(a[0].cpu().numpy().astype(np.float32))
        best = max(best, info["coverage"]); t += 1; done = term or trunc
    succ.append(bool(info["is_success"])); final_cov.append(info["coverage"]); max_cov.append(best)
    calls.append(len(call_ms) - n0); ep_len.append(t)
    print(f"ep {ep:2d} seed {seed}: success={succ[-1]} final_cov={final_cov[-1]:.3f} max_cov={best:.3f} "
          f"len={t} calls={calls[-1]}", flush=True)

row = {
    "ckpt": args.repo, "k": cfg.horizon, "mode": f"m={cfg.n_action_steps}", "train_steps": "",
    "train_seed": "", "weights": "pretrained", "episodes": args.episodes, "seed0": args.seed0,
    "success_rate": round(float(np.mean(succ)), 4),
    "mean_final_coverage": round(float(np.mean(final_cov)), 4),
    "mean_max_coverage": round(float(np.mean(max_cov)), 4),
    "ms_per_call": round(float(np.mean(call_ms)), 4),
    "calls_per_episode": round(float(np.mean(calls)), 1),
    "mean_ep_len": round(float(np.mean(ep_len)), 1),
    "device": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu",
}
print(row, flush=True)
os.makedirs(args.episodes_dir, exist_ok=True)
with open(os.path.join(args.episodes_dir, "diffusion_pusht__dp__pretrained.json"), "w") as f:
    json.dump({**row, "per_episode": [
        {"seed": args.seed0 + i, "success": succ[i], "final_cov": final_cov[i], "max_cov": max_cov[i],
         "len": ep_len[i], "calls": calls[i]} for i in range(len(succ))]}, f, indent=1)
with open(args.results, "a+", newline="") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    f.seek(0, os.SEEK_END)
    wr = csv.DictWriter(f, fieldnames=list(row))
    if f.tell() == 0: wr.writeheader()
    wr.writerow(row)
    f.flush(); os.fsync(f.fileno())
    fcntl.flock(f, fcntl.LOCK_UN)
