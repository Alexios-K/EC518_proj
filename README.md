# EC518 final project: action chunking on PushT

Does action chunking alone help behavior cloning on PushT? Results and analysis are in `FINDINGS.md`.

## Setup (BU SCC)
`source env.sh` activates the main env (`.env`, torch 2.4.1+cu121) and points every cache at project space.
The Diffusion Policy reference uses a separate env (`.env_lerobot`, torch 2.6 + lerobot 0.4.4).
Exact package versions are in `requirements-main.txt` and `requirements-lerobot.txt`.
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

## Jobs (SGE)
```
qsub -t 1-4  -v PLAN=plans/step1_seeds.txt  run_array.qsub   # k=1,8 x seeds 1,2
qsub -t 1-12 -v PLAN=plans/step2_ksweep.txt run_array.qsub   # k=2,4,16,32 x seeds 0,1,2
qsub run_dp.qsub                                             # Diffusion Policy reference
qsub run_failures.qsub                                       # CPU only
```
The scripts are idempotent: finished checkpoints and evaluations are skipped. GPU jobs avoid the Blackwell
(RTX PRO 6000) nodes, because these torch builds have no kernels for them.
