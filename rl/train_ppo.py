"""PPO on PushT (state obs) with action chunks of length k.

  python rl/train_ppo.py --k 8 --seed 0 --env_steps 3000000

Held equal across k:
  * budget in REAL env steps (each decision counts as the env steps it executed, via info["chunk_steps"])
  * real-time discounting: gamma_chunk = 0.99^k; GAE lambda = 0.95^k (--lam_mode time; 'decision' keeps 0.95)
  * env steps per PPO update (~4096: 16 envs x 256/k decisions), so every k gets the same number of updates and
    gradient steps (4 minibatches x 10 epochs per update); larger k simply has fewer, longer transitions per update
  * network (MLP 256x256, separate policy/value), learning rate, clip range, reward normalization
Evaluation every --eval_every env steps (and at 0): 50 fixed start states (env seeds 100000..100049, same as the
imitation-learning evaluation), deterministic (mean) actions, env's own termination at success.
Writes rl/results/k{k}_s{seed}/eval.csv and the final model.
"""
import argparse, csv, json, os, sys, time
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor, VecNormalize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from envs import make_env, GAMMA_STEP


def main():
    # everything runs inside main(): SubprocVecEnv workers (forkserver) re-import this file,
    # and must not re-run training themselves
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--env_steps", type=int, default=3_000_000)
    p.add_argument("--n_envs", type=int, default=16)
    p.add_argument("--steps_per_update", type=int, default=4096, help="env steps per PPO rollout (all envs)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lam_mode", choices=["time", "decision"], default="time")
    p.add_argument("--eval_every", type=int, default=100_000)
    p.add_argument("--eval_episodes", type=int, default=50)
    p.add_argument("--eval_seed0", type=int, default=100_000)
    p.add_argument("--terminate_on_success", action="store_true", help="train with the env's success termination")
    p.add_argument("--vec", choices=["subproc", "dummy"], default="subproc")
    # demo-initialized fine-tuning (all off by default; scratch runs are unaffected)
    p.add_argument("--init", default=None, help="SB3 model zip from rl/bc_pretrain.py to start the policy from")
    p.add_argument("--value_warmup", type=int, default=0,
                   help="env steps at the start during which only the critic learns (actor frozen)")
    p.add_argument("--init_std", type=float, default=None,
                   help="with --init: overwrite the loaded exploration std (in [-1, 1] action units). The BC policy's "
                        "own 0.22 is ~57 px of noise per step and cuts its coverage from ~0.3 to ~0.09")
    p.add_argument("--target_kl", type=float, default=None, help="PPO early stop per update (SB3 target_kl)")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    k = args.k
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", f"k{k}_s{args.seed}")
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(1)

    gamma = GAMMA_STEP ** k
    lam = 0.95 ** k if args.lam_mode == "time" else 0.95
    n_steps = max(1, args.steps_per_update // (args.n_envs * k))          # decisions per env per rollout
    batch = max(1, n_steps * args.n_envs // 4)
    cfg = {**vars(args), "gamma_chunk": gamma, "gae_lambda": lam, "n_steps": n_steps, "batch_size": batch,
           "out": out}
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    print(json.dumps(cfg), flush=True)


    def thunk(i):
        def f():
            e = make_env(k, train=True, terminate_on_success=args.terminate_on_success)
            e.reset(seed=args.seed * 1000 + i)
            e.action_space.seed(args.seed * 1000 + i)
            return e
        return f


    Vec = SubprocVecEnv if args.vec == "subproc" else DummyVecEnv
    venv = VecNormalize(VecMonitor(Vec([thunk(i) for i in range(args.n_envs)])),
                        norm_obs=False, norm_reward=True, gamma=gamma)
    eval_env = make_env(k, train=False)


    def evaluate(model):
        succ, fin, mx = [], [], []
        for i in range(args.eval_episodes):
            obs, info = eval_env.reset(seed=args.eval_seed0 + i)
            done, best = False, 0.0
            while not done:
                a, _ = model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = eval_env.step(a)
                best = max(best, info["coverage"]); done = term or trunc
            succ.append(bool(info["is_success"])); fin.append(info["coverage"]); mx.append(best)
        return float(np.mean(succ)), float(np.mean(fin)), float(np.mean(mx))


    class EnvStepBudget(BaseCallback):
        """Counts real env steps, evaluates on schedule, and stops training at the env-step budget."""

        def __init__(self):
            super().__init__()
            self.env_steps, self.next_eval, self.t0 = 0, 0, time.time()
            self.f = open(os.path.join(out, "eval.csv"), "w", newline="")
            self.w = csv.writer(self.f)
            self.w.writerow(["env_steps", "decisions", "success_rate", "mean_final_coverage", "mean_max_coverage",
                             "train_ep_coverage", "minutes"])
            self.ep_cov = []

        def _eval(self):
            s, c, m = evaluate(self.model)
            tr = float(np.mean(self.ep_cov[-64:])) if self.ep_cov else float("nan")
            row = [self.env_steps, self.num_timesteps, s, round(c, 4), round(m, 4), round(tr, 4),
                   round((time.time() - self.t0) / 60, 2)]
            self.w.writerow(row); self.f.flush()
            print(f"env_steps={self.env_steps:>8d} success={s:.2f} final_cov={c:.3f} max_cov={m:.3f} "
                  f"train_final_cov={tr:.3f} min={row[-1]}", flush=True)
            self.next_eval += args.eval_every

        def _on_training_start(self):
            self._eval()

        def _on_step(self):
            for info, d in zip(self.locals["infos"], self.locals["dones"]):
                self.env_steps += info.get("chunk_steps", 1)
                if d: self.ep_cov.append(info["coverage"])
            if frozen and self.env_steps >= args.value_warmup:
                set_actor_trainable(True); frozen.clear()
                print(f"env_steps={self.env_steps}: value warm-up over, actor unfrozen", flush=True)
            if self.env_steps >= self.next_eval:
                self._eval()
            return self.env_steps < args.env_steps

        def _on_training_end(self):
            self.f.close()


    model = PPO("MlpPolicy", venv, learning_rate=args.lr, n_steps=n_steps, batch_size=batch, n_epochs=10,
                gamma=gamma, gae_lambda=lam, clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
                target_kl=args.target_kl,
                policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])), seed=args.seed, verbose=0,
                device="cpu")
    frozen = []   # non-empty while the actor is frozen for value warm-up

    def set_actor_trainable(flag):
        pol = model.policy
        for prm in list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters()) + [pol.log_std]:
            prm.requires_grad_(flag)

    if args.init:
        init = PPO.load(args.init, device="cpu")
        assert init.policy.action_net.out_features == model.policy.action_net.out_features, "k mismatch"
        model.policy.load_state_dict(init.policy.state_dict())   # actor + log_std from BC; critic is BC's untrained one
        if args.init_std is not None:
            with torch.no_grad():
                model.policy.log_std.fill_(float(np.log(args.init_std)))
        print(f"initialized policy from {args.init} (std={model.policy.log_std.exp().mean().item():.3f})", flush=True)
    if args.value_warmup > 0:
        set_actor_trainable(False); frozen.append(True)
    cb = EnvStepBudget()
    # total_timesteps is in decisions x envs; set it high and let the env-step callback stop training
    model.learn(total_timesteps=10 * args.env_steps, callback=cb)
    model.save(os.path.join(out, "model.zip"))
    venv.save(os.path.join(out, "vecnormalize.pkl"))
    print(f"done: {cb.env_steps} env steps in {(time.time() - cb.t0) / 60:.1f} min", flush=True)
    venv.close()


if __name__ == "__main__":
    main()
