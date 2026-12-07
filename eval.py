"""Evaluate a chunked BC policy on gym_pusht with fixed seeds.

Execution modes:
  --m M        query the net, execute the first M of the k predicted actions open-loop, then re-plan (1 <= M <= k)
  --ensemble   query every step; the action for step t is a weighted average of every prediction made for t
               (ACT temporal ensembling: w_i = exp(-w * i), i = 0 for the OLDEST prediction)
Appends one row to results.csv.
"""
import argparse, csv, fcntl, json, os, time
from collections import deque
import numpy as np
import torch
import gymnasium as gym
import gym_pusht  # noqa: F401  (registers the env)

from common import Policy, MinMax, IMG, CROP

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
g = p.add_mutually_exclusive_group()
g.add_argument("--m", type=int, default=None)
g.add_argument("--ensemble", action="store_true")
p.add_argument("--ens_w", type=float, default=0.01, help="ACT temporal-ensemble decay")
p.add_argument("--episodes", type=int, default=50)
p.add_argument("--seed0", type=int, default=100_000, help="episode i uses env seed seed0 + i")
p.add_argument("--no_ema", action="store_true")
p.add_argument("--results", default="results.csv")
p.add_argument("--save_video", default=None, help="dir to write mp4s of the first 3 episodes")
p.add_argument("--episodes_dir", default="results/episodes", help="per-episode JSON output")
p.add_argument("--skip_existing", action="store_true",
               help="exit if results.csv already has a row for this ckpt/mode/weights/seed0/episodes")
args = p.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
k = ck["k"]
if not args.ensemble:
    args.m = args.m or k
    assert 1 <= args.m <= k, f"m={args.m} must be in [1, k={k}]"
model = Policy(k).to(dev).eval()
model.load_state_dict(ck["model" if args.no_ema else "ema"])
s_norm = MinMax(**ck["s_norm"]).to(dev)
a_norm = MinMax(**ck["a_norm"]).to(dev)
c0 = (IMG - CROP) // 2
mode = "ensemble" if args.ensemble else f"m={args.m}"
weights = "raw" if args.no_ema else "ema"
print(f"ckpt={args.ckpt} k={k} mode={mode} device={dev}", flush=True)

if args.skip_existing and os.path.exists(args.results):
    with open(args.results) as f:
        for r in csv.DictReader(f):
            if (r["ckpt"], r["mode"], r["weights"], int(r["seed0"]), int(r["episodes"])) == \
                    (os.path.basename(args.ckpt), mode, weights, args.seed0, args.episodes):
                print("already in results.csv -> skipping", flush=True)
                raise SystemExit(0)

call_ms = []


@torch.no_grad()
def query(obs):
    """One network call -> (k,2) array of env-space actions. Times the forward pass only (GPU-synced)."""
    im = torch.from_numpy(obs["pixels"]).to(dev).permute(2, 0, 1)[None, :, c0:c0 + CROP, c0:c0 + CROP].float() / 255.0
    pos = s_norm.norm(torch.as_tensor(obs["agent_pos"], dtype=torch.float32, device=dev)[None])
    if dev.type == "cuda": torch.cuda.synchronize()
    t = time.perf_counter()
    out = model(im, pos)
    if dev.type == "cuda": torch.cuda.synchronize()
    call_ms.append((time.perf_counter() - t) * 1e3)
    return a_norm.unnorm(out[0]).clamp(0, 512).cpu().numpy()


# warm-up (cudnn autotune, allocator) so the timing reflects steady state
_dummy = {"pixels": np.zeros((IMG, IMG, 3), np.uint8), "agent_pos": np.zeros(2)}
for _ in range(10): query(_dummy)
call_ms.clear()

env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
succ, final_cov, max_cov, calls_per_ep, ep_len = [], [], [], [], []
for ep in range(args.episodes):
    obs, info = env.reset(seed=args.seed0 + ep)
    n_calls0 = len(call_ms)
    queue = deque()
    preds = {}  # ensemble: step t -> list of predictions for t, oldest first
    frames = []
    best, t, done = 0.0, 0, False
    while not done:
        if args.ensemble:
            chunk = query(obs)
            for i in range(k):
                preds.setdefault(t + i, []).append(chunk[i])
            P = np.stack(preds.pop(t))                       # oldest first
            w = np.exp(-args.ens_w * np.arange(len(P)))
            a = (w[:, None] * P).sum(0) / w.sum()
        else:
            if not queue:
                queue.extend(query(obs)[: args.m])
            a = queue.popleft()
        obs, r, term, trunc, info = env.step(a.astype(np.float32))
        best = max(best, info["coverage"]); t += 1; done = term or trunc
        if args.save_video and ep < 3: frames.append(env.render())
    succ.append(bool(info["is_success"])); final_cov.append(info["coverage"]); max_cov.append(best)
    calls_per_ep.append(len(call_ms) - n_calls0); ep_len.append(t)
    if args.save_video and ep < 3:
        import imageio; os.makedirs(args.save_video, exist_ok=True)
        imageio.mimsave(os.path.join(args.save_video, f"ep{ep}.mp4"), frames, fps=10)
    print(f"ep {ep:2d} seed {args.seed0 + ep}: success={succ[-1]} final_cov={final_cov[-1]:.3f} "
          f"max_cov={best:.3f} len={t} calls={calls_per_ep[-1]}", flush=True)

row = {
    "ckpt": os.path.basename(args.ckpt), "k": k, "mode": mode, "train_steps": ck["args"]["steps"],
    "train_seed": ck["args"]["seed"], "weights": weights,
    "episodes": args.episodes, "seed0": args.seed0,
    "success_rate": round(float(np.mean(succ)), 4),
    "mean_final_coverage": round(float(np.mean(final_cov)), 4),
    "mean_max_coverage": round(float(np.mean(max_cov)), 4),
    "ms_per_call": round(float(np.mean(call_ms)), 4),
    "calls_per_episode": round(float(np.mean(calls_per_ep)), 1),
    "mean_ep_len": round(float(np.mean(ep_len)), 1),
    "device": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu",
}
print(row, flush=True)

# per-episode outcomes (for paired comparisons and failure analysis)
os.makedirs(args.episodes_dir, exist_ok=True)
tag = f"{os.path.splitext(os.path.basename(args.ckpt))[0]}__{mode.replace('=', '')}__{weights}"
with open(os.path.join(args.episodes_dir, tag + ".json"), "w") as f:
    json.dump({**row, "per_episode": [
        {"seed": args.seed0 + i, "success": succ[i], "final_cov": final_cov[i], "max_cov": max_cov[i],
         "len": ep_len[i], "calls": calls_per_ep[i]} for i in range(len(succ))]}, f, indent=1)

# append under an exclusive lock: several array tasks may finish at the same time
with open(args.results, "a+", newline="") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    f.seek(0, os.SEEK_END)
    wr = csv.DictWriter(f, fieldnames=list(row))
    if f.tell() == 0: wr.writeheader()
    wr.writerow(row)
    f.flush(); os.fsync(f.fileno())
    fcntl.flock(f, fcntl.LOCK_UN)
