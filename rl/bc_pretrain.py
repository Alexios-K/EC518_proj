"""Demo initialization for PPO: behavior-clone the PPO actor on the PushT demos, per chunk length k.

  python rl/bc_pretrain.py --k 8 --seed 0          # -> rl/bc/k8_s0.zip (an SB3 PPO model; actor trained, critic untouched)

* Inputs are exactly what PPO sees: the stored demo state [agent_x, agent_y, block_x, block_y, angle] passed through
  StateFeatures. The stored block position is the pymunk body position, which is what the env's state observation
  reports. Do NOT go through env.reset(options={"reset_to_state": s}): for legacy compatibility gym_pusht sets the
  block's position before its angle, and setting the angle rotates the body about its center of mass, so the block
  ends up ~87 px from where it was in the demo (demo final states: coverage 0.85 as stored vs. 0.15 after
  reset_to_state). That mismatch made the first BC inits no better than an untrained policy.
* Targets: the next k demo actions, scaled to the agent's [-1, 1] action space (a / 256 - 1). Steps past the end
  of an episode are padded and masked out of the loss (MSE on the Gaussian mean), as in the IL experiments.
* The network is the PPO MlpPolicy used by train_ppo.py (pi/vf 256x256, tanh); only the actor (policy MLP +
  action head) is trained here. The exploration std starts at exp(--log_std_init).
"""
import argparse, os, sys, time
import numpy as np
import torch
import zarr
import gymnasium as gym
import gym_pusht  # noqa: F401
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from envs import make_env, StateFeatures, GAMMA_STEP

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("--k", type=int, required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, default=30_000)
p.add_argument("--bs", type=int, default=256)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--log_std_init", type=float, default=-1.5)
p.add_argument("--data", default=os.path.join(HERE, "..", "data/pusht/pusht_cchi_v7_replay.zarr"))
p.add_argument("--eval_episodes", type=int, default=50)
p.add_argument("--eval_seed0", type=int, default=100_000)
p.add_argument("--out", default=None)
args = p.parse_args()
k = args.k
out = args.out or os.path.join(HERE, "bc", f"k{k}_s{args.seed}.zip")
os.makedirs(os.path.dirname(out), exist_ok=True); os.makedirs(os.path.join(HERE, "bc"), exist_ok=True)
torch.manual_seed(args.seed); np.random.seed(args.seed); torch.set_num_threads(4)

# ---- observations as the env reports them: the stored state itself (see docstring), angle wrapped like get_obs ----
z = zarr.open(args.data, "r")
state = z["data/state"][:].astype(np.float64); action = z["data/action"][:].astype(np.float32)
ends = z["meta/episode_ends"][:]
feat = StateFeatures(gym.make("gym_pusht/PushT-v0", obs_type="state"))
X = np.stack([feat.observation(np.r_[s[:4], s[4] % (2 * np.pi)]) for s in state]).astype(np.float32)
N = len(X)
ep_end = np.repeat(ends, np.diff(ends, prepend=0))
A = action / 256.0 - 1.0                                              # agent action space [-1, 1]
offs = np.arange(k)
tgt = np.minimum(np.arange(N)[:, None] + offs, ep_end[:, None] - 1)   # pad with the episode's last action
mask = (np.arange(N)[:, None] + offs < ep_end[:, None]).astype(np.float32)
Y = A[tgt].reshape(N, 2 * k)                                          # (N, 2k): [x0, y0, x1, y1, ...]
M = np.repeat(mask, 2, axis=1)
X, Y, M = map(torch.from_numpy, (X, Y, M))
print(f"{len(ends)} demos, {N} samples, k={k}", flush=True)

# ---- the PPO policy network (same construction as train_ppo.py) ----
venv = DummyVecEnv([lambda: make_env(k, train=True)])
model = PPO("MlpPolicy", venv, gamma=GAMMA_STEP ** k, seed=args.seed, device="cpu",
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=args.log_std_init))
pol = model.policy
actor = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
opt = torch.optim.Adam(actor, lr=args.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
gen = torch.Generator().manual_seed(args.seed); t0 = time.time()
for step in range(1, args.steps + 1):
    idx = torch.randint(0, N, (args.bs,), generator=gen)
    mean = pol.get_distribution(X[idx]).distribution.mean
    loss = (((mean - Y[idx]) ** 2) * M[idx]).sum() / M[idx].sum()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if step % 5000 == 0:
        print(f"step {step} mse {loss.item():.5f} ({(time.time() - t0) / 60:.1f} min)", flush=True)

# ---- quick check of the initialized policy on the same 50 evaluation start states ----
ev = make_env(k, train=False); succ, cov = [], []
for i in range(args.eval_episodes):
    o, info = ev.reset(seed=args.eval_seed0 + i); done = False
    while not done:
        a, _ = model.predict(o, deterministic=True)
        o, r, te, tr, info = ev.step(a); done = te or tr
    succ.append(info["is_success"]); cov.append(info["coverage"])
print(f"BC init k={k}: success={np.mean(succ):.2f} mean_final_coverage={np.mean(cov):.3f}", flush=True)
model.save(out)
print("saved", out, flush=True)
