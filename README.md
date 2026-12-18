# EC518 final project: action chunking on PushT

Does action chunking alone help behavior cloning on PushT? Results and analysis are in `FINDINGS.md`.

## Setup (BU SCC)
`source env.sh` activates the main env (`.env`, torch 2.4.1+cu121) and points every cache at project space.
The Diffusion Policy reference uses a separate env (`.env_lerobot`, torch 2.6 + lerobot 0.4.4).
The PPO experiments use a third env (`.env_rl`: Python 3.10, CPU-only torch 2.8, stable-baselines3 2.9, gym-pusht 0.1.8).
Exact package versions are in `requirements-main.txt`, `requirements-lerobot.txt` and `requirements-rl.txt`.
The data (`data/pusht/pusht_cchi_v7_replay.zarr`, from the Diffusion Policy `pusht.zip`), the environments
and the checkpoints (`ckpt/`) are not tracked in git.

## Pipeline
| file | what it does |
|---|---|
| `train.py --k K --seed S` | train one chunked BC policy (CNN + MLP, masked L1 over the chunk) |
| `eval.py --ckpt C --m M` / `--ensemble` | 50 fixed-seed episodes, appends to `results.csv`, per-episode JSON in `results/episodes/` |
| `eval_dp.py` | same evaluation for pretrained `lerobot/diffusion_pusht` |
| `analyze.py` | `summary.csv`, `paired.json`, figures in `figs/` |
| `failures.py` | videos and rough categories for failed episodes in `failures/` |
| `render.py` | single-rollout GIF/filmstrip for slides |
| `tools/` | one-off helpers (log backfill, freeze check) |

### Reinforcement learning (`rl/`, run with `.env_rl`, CPU only)
| file | what it does |
|---|---|
| `rl/envs.py` | PushT with state observations; wrappers for k-step action chunks (discounted reward sum), feature scaling, and no termination at success during training |
| `rl/train_ppo.py --k K --seed S --env_steps N` | PPO with chunk length k, equal env-step budget and real-time discounting for every k; evaluates every 100k steps on the same 50 start states → `rl/<outdir>/k{K}_s{S}/eval.csv` |
| `rl/bc_pretrain.py --k K --seed S` | behavior-clones the PPO policy network on the demos (state obs) → `rl/bc/k{K}_s{S}.zip`, the starting point for `train_ppo.py --init` |
| `rl/plot_bcinit.py --results rl/<outdir> --tag T` | BC-initialized vs. scratch PPO curves → `rl/figs/bcinit_vs_scratch_T.{png,pdf}` |
| `rl/plot.py --results rl/<outdir> --tag T` | learning curves `rl/figs/coverage_vs_steps_T.{png,pdf}` and `rl/summary_T.csv` |
| `rl/plans/*.txt` | one line per array task: `K SEED ENV_STEPS OUTDIR [bcinit]` |

## Jobs (SGE)
```
qsub -t 1-4  -v PLAN=plans/step1_seeds.txt  run_array.qsub   # k=1,8 x seeds 1,2
qsub -t 1-12 -v PLAN=plans/step2_ksweep.txt run_array.qsub   # k=2,4,16,32 x seeds 0,1,2
qsub run_dp.qsub                                             # Diffusion Policy reference
qsub run_failures.qsub                                       # CPU only

# reinforcement learning (CPU, 16 cores per task)
qsub -t 1-12 -v PLAN=rl/plans/grid_10M.txt    rl/run_rl.qsub    # PPO from scratch: k=1,2,4,8 x seeds 0,1,2, 10M env steps
qsub -t 1-12 -v PLAN=rl/plans/bcinit_grid.txt rl/run_rl.qsub    # BC-initialized PPO, 2M env steps
qsub -t 1-2  -v PLAN=rl/plans/bcinit_smoke_std08.txt rl/run_rl.qsub  # BC-init smoke test, k=1 and k=8, 1M steps
```
The scripts are idempotent: finished checkpoints and evaluations are skipped. GPU jobs avoid the Blackwell
(RTX PRO 6000) nodes, because these torch builds have no kernels for them. RL runs whose `model.zip` exists, and
BC inits in `rl/bc/` that already exist, are reused. Outputs of the buggy first BC-init smoke test (block misplaced
by `reset_to_state`, see `FINDINGS.md` finding 14) are kept in `rl/_stale_legacy_reset/` and not used.
