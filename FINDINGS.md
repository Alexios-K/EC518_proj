# Findings: does action chunking alone help imitation learning on PushT?

EC518 final project. All numbers below are produced by the scripts in this repo from `results.csv`,
`results/episodes/*.json` and `failures/`. Last updated 2026-12-07.

## What was run

- **Data**: the original Diffusion Policy PushT demos (`pusht_cchi_v7_replay.zarr`): 206 episodes, 25,650 steps,
  96×96 RGB + agent (x, y), 2-D target-position actions.
- **Policy** (`common.py`, `train.py`): a 5-layer CNN (3×3 conv, 32→64→128→256→256 channels, GroupNorm + ReLU,
  84×84 random crop) → 256-d feature, concatenated with the agent position → MLP (512, 512) → k×2 actions.
  L1 loss on min-max-normalized actions, averaged over the chunk. Steps past the end of an episode are padded
  and masked out of the loss. Only one frame of observation (no history).
- **Identical training for every k**: 50k steps, batch 256, AdamW 3e-4 with cosine decay, EMA 0.999.
  Each seed uses the same data order, crops and CNN initialization for every k.
- **Grid**: k ∈ {1, 2, 4, 8, 16, 32} × training seeds {0, 1, 2} = 18 checkpoints.
- **Evaluation** (`eval.py`): 50 episodes on fixed start states (env seeds 100000–100049, identical for every run),
  300-step limit. Success means coverage ≥ 0.95 (gym-pusht's threshold). Execution modes:
  - m=1: re-plan every step
  - m=k: execute the whole chunk, then re-plan
  - m=4: k=8 only
  - temporal ensemble: ACT-style, w = 0.01
- **Reference**: pretrained `lerobot/diffusion_pusht` (`eval_dp.py`) on the same 50 start states.
- **Compute**: 9.3 GPU-hours in total, over 19 GPU jobs and array tasks.

## Summary table

Mean ± standard error **across the 3 training seeds**, each seed evaluated on 50 episodes (`summary.csv`).
At k=1 the three execution modes are the same policy.
The Diffusion Policy row is a single pretrained model, so its SE is across the 50 episodes.

| policy | k | mode | success | final coverage | calls / episode |
|---|---|---|---|---|---|
| BC | 1 | (all) | 0.16 ± 0.05 | 0.56 ± 0.00 | 278 |
| BC | 2 | m=1 | 0.16 ± 0.01 | 0.57 ± 0.03 | 280 |
| BC | 2 | m=2 | 0.25 ± 0.04 | 0.61 ± 0.02 | 135 |
| BC | 2 | ensemble | 0.30 ± 0.04 | 0.63 ± 0.01 | 264 |
| BC | 4 | m=1 | 0.25 ± 0.04 | 0.57 ± 0.03 | 270 |
| BC | 4 | m=4 | 0.32 ± 0.05 | 0.69 ± 0.01 | 65 |
| BC | 4 | ensemble | 0.26 ± 0.02 | 0.63 ± 0.03 | 265 |
| BC | 8 | m=1 | 0.21 ± 0.02 | 0.56 ± 0.02 | 270 |
| BC | 8 | m=4 | 0.34 ± 0.01 | 0.69 ± 0.03 | 65 |
| BC | 8 | **m=8** | **0.42 ± 0.01** | 0.69 ± 0.03 | 31 |
| BC | 8 | ensemble | 0.35 ± 0.06 | 0.69 ± 0.02 | 253 |
| BC | 16 | m=1 | 0.17 ± 0.02 | 0.56 ± 0.02 | 278 |
| BC | 16 | m=16 | 0.20 ± 0.02 | 0.40 ± 0.01 | 17 |
| BC | 16 | ensemble | 0.19 ± 0.05 | 0.42 ± 0.01 | 276 |
| BC | 32 | m=1 | 0.13 ± 0.01 | 0.42 ± 0.02 | 284 |
| BC | 32 | m=32 | 0.05 ± 0.01 | 0.17 ± 0.01 | 10 |
| BC | 32 | ensemble | 0.01 ± 0.01 | 0.06 ± 0.01 | 299 |
| Diffusion Policy (pretrained) | 16 (horizon) | m=8 | 0.56 ± 0.07 | 0.84 ± 0.03 | 29 |

## Figures

PNG and PDF versions of each figure are in `figs/`.

- `figs/a_metric_vs_k.png`: success and final coverage vs. k (log scale), one line per execution mode,
  with Diffusion Policy as a dashed line.
- `figs/b_k1_vs_k8.png`: k=1 vs. k=8 for m = 1, 4, 8 and ensemble; the dots are individual seeds.
- `figs/c_calls_vs_success.png`: network calls per episode vs. success.
- Failure videos and filmstrips are in `failures/<config>/seed*.mp4` and `*_strip.png`. The categories are in
  `failures/failures.csv` (heuristic) and `failures/review.csv` (checked by hand).

## Findings

1. **Training on chunks does not help by itself.** k=8 re-planning every step (m=1) vs. k=1 is the same network,
   seed and data order, differing only in training targets.
   - Success: +0.05 (seeds: +0.10, +0.14, −0.10), 95% t-interval [−0.27, +0.37].
     The hierarchical bootstrap gives [−0.11, +0.18].
   - Final coverage: +0.01, interval [−0.07, +0.08].
   - Over all 150 paired episodes, McNemar p = 0.35.
   - With 3 seeds the test is weak, so an effect of about ±0.1 success can't be ruled out. Within each seed's
     own runs, though, coverage is flat (0.56 for k=1 vs. 0.56 for k=8, m=1).
2. **Executing the chunk is what helps.**
   - k=8 with m=8 beats k=1 by +0.26 success: per seed +0.28, +0.32, +0.18; 95% interval [+0.08, +0.44].
   - It also beats the same k=8 network re-planning every step by +0.21 [+0.07, +0.36].
   - It does this with 9× fewer network calls (31 vs. 278 per episode).
   - Temporal ensembling gives a similar coverage gain over k=1 (+0.14 [+0.07, +0.21]), but its success gain
     varies by seed (+0.24, +0.34, −0.02) and is not significant.
3. **Too-long chunks hurt.** Performance rises up to k=8 and collapses beyond it.
   - Full-chunk success: 0.25 → 0.32 → 0.42 → 0.20 → 0.05 for k = 2 → 32.
   - At k=16 the full-chunk mode reaches a high *max* coverage (0.74) but ends low (0.40).
     Open-loop chunks that long push the block past the goal.
   - At k=32 even m=1 is worse than k=1 (coverage 0.42 vs. 0.56): fitting 32 future steps from one frame seems
     to degrade the first action too.
   - The best k is therefore around 8, with only 3 seeds per point.
4. **Why execution helps: re-planning every step lets the policy freeze.**
   - Re-running every failed episode of the seed-0 models, the agent is frozen for its last 100 steps
     (moves < 5 px) in:
     - 10 of 44 failures (23%) for k=1
     - 21 of 39 (54%) for k=8 with m=1
     - 0 of 30 for k=8 with m=8
     - 0 of 49 for k=32
   - A policy that maps one frame to one action has fixed points: if the agent stops, the image doesn't change,
     so the next command is the same one. A chunk keeps moving through those points.
   - By hand, the k=1 failures were 4 stuck and 1 overshoot. k=8 (m=8) had 2 wrong side, 1 overshoot and
     2 other (wandering or slow). k=32 had 3 wrong side and 2 other.
   - Long chunks fail by pushing confidently in the wrong direction, not by freezing.
   - These are 5 episodes per config, so the category counts are only illustrative.
5. **Diffusion Policy is still clearly better**: 0.56 ± 0.07 success and 0.84 final coverage, against 0.42 ± 0.01
   and 0.69 for our best setting (k=8, m=8). It is not a controlled comparison:
   - It uses 2 observation frames, a ResNet-18 encoder and a 16-step horizon executed 8 at a time.
   - It is a generative model with 100 denoising steps per call: about 550 ms per call vs. about 1 ms for ours,
     with a similar number of calls (29 vs. 31 per episode).

## Caveats

- **3 training seeds per configuration.** The SEs are based on n=3 and the t-intervals are wide. Seed-to-seed
  spread is about as large as some of the differences between modes; for example, k=1 success is 0.12, 0.10
  and 0.26 for seeds 0, 1 and 2.
- **50 evaluation episodes per run.** The binomial SE of one run's success rate is about ±0.06.
- **Timings were measured on different GPUs.** Runs landed on V100, A40, L40S and A100 nodes, so `ms_per_call`
  is only comparable within one GPU type. Calls per episode is the device-independent compute measure.
- **Failure re-runs were on CPU.** Two of the k=32 failures did not reproduce on CPU (open-loop 32-step chunks
  amplify tiny floating-point differences), so the next failures were used instead. The freezing counts come
  from the CPU re-runs of the logged failures.
- **Failure categories are rough.** They come from simple trajectory rules, checked against the filmstrips;
  one k=32 label was changed by hand.
