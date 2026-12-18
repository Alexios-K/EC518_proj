# Findings: does action chunking alone help imitation learning on PushT?

EC518 final project. All numbers below are produced by the scripts in this repo from `results.csv`,
`results/episodes/*.json` and `failures/`. Last updated 2026-12-17.
A second part, [Reinforcement learning with action chunks](#reinforcement-learning-with-action-chunks), asks
the same question for PPO; its numbers come from `rl/results_10M/*/eval.csv`
(PPO from scratch) and `rl/results_bcinit/*/eval.csv` (PPO initialized from behavior cloning).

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

## Reinforcement learning with action chunks

Does the same idea help an agent that learns from reward instead of demos? Code is in `rl/`.

### What was run

- **Environment** (`rl/envs.py`): `gym_pusht/PushT-v0` with **state** observations: agent (x, y), block (x, y)
  and block angle as (sin, cos), scaled to [-1, 1]. This is not the 96×96 image the BC policies see.
  - Reward: clip(coverage / 0.95, 0, 1) at every step.
  - During training the episode does not end at success, so the best policy reaches the goal and stays there.
    Without this change, finishing early would give up reward. Evaluation uses the env's normal termination.
  - One decision = k env actions. The reward returned is their discounted sum.
- **Agent** (`rl/train_ppo.py`): Stable-Baselines3 PPO.
  - Separate 256×256 MLPs for the policy and the value function.
  - lr 3e-4, clip 0.2, no entropy bonus, reward normalization.
  - 16 parallel envs, ~4096 env steps per update, 10 epochs × 4 minibatches.
- **Same for every k**:
  - budget in *real env steps*: 10M per run
  - discounting in real time: γ = 0.99 per env step, so 0.99^k per decision; GAE λ = 0.95^k
  - env steps per update, so every k gets the same number of gradient steps
- **Grid**: k ∈ {1, 2, 4, 8} × seeds {0, 1, 2} = 12 runs, CPU only, 17.0 node-hours in total.
- **Evaluation**: every 100k env steps on the same 50 start states as the imitation runs (env seeds
  100000–100049), using the policy's mean action, 300-step limit. Success means coverage ≥ 0.95, as above.
  The number reported per run is the mean final coverage over its last 11 evaluations (9M–10M steps), which
  smooths out evaluation noise.

### Results

Mean ± standard error across the 3 seeds. Policy std is the mean of the learned per-action exploration std
at 10M steps, in the [-1, 1] action space (1.0 = 256 px).

| k | success | final coverage | per seed | policy std at 10M | wall time / run |
|---|---|---|---|---|---|
| 1 | 0.00 | 0.17 ± 0.03 | 0.22, 0.14, 0.14 | 0.06 | 124 min |
| 2 | 0.00 | 0.28 ± 0.04 | 0.26, 0.21, 0.36 | 0.12 | 83 min |
| 4 | 0.00 | **0.41 ± 0.05** | 0.46, 0.46, 0.33 | 0.23 | 80 min |
| 8 | 0.00 | 0.33 ± 0.03 | 0.39, 0.29, 0.30 | 0.45 | 53 min |

An untrained policy reaches 0.11 final coverage. Across all 12 runs and all 101 evaluations each, only one
episode succeeded: k=2 seed 2 at 10M.

Figure: `rl/figs/coverage_vs_steps_10M.png` shows evaluation coverage and success vs. env steps, one line per
k, with the band showing the min–max across seeds. Table: `rl/summary_10M.csv`.

### Findings

6. **PPO from scratch does not solve PushT in 10M steps, for any k.** The agents learn to push the block toward
   the goal but not to line it up. Even the best setting (k=4, 0.41 coverage) is well below the weakest BC
   policy from the first part (k=1, 0.56). The two are not a controlled comparison: the observations differ
   (state vs. image) and so does the training signal.
7. **Action chunks make PPO learn much faster.** Welch 95% intervals on the final-coverage difference
   (3 vs. 3 seeds):
   - k=4 − k=1: +0.25 [+0.09, +0.41], p = 0.01. Every k=4 seed beats every k=1 seed.
   - k=8 − k=1: +0.16 [+0.05, +0.27], p = 0.02
   - k=2 − k=1: +0.11 [−0.04, +0.26], p = 0.11
   - k=1 hardly improves after 3M steps.

   A likely reason is that one decision covers k steps, so credit for an action has to be passed back over
   300/k decisions instead of 300. In the same way, random exploration noise held across a chunk moves the
   agent coherently instead of jittering every step.
8. **The pattern rises and then falls, as for imitation, but this grid can't place the peak.** k=4 is ahead of
   k=8 (+0.09 [−0.07, +0.25], p = 0.19), but the seeds overlap. None of the runs has converged, so these are
   learning speeds, not final performance:
   - k=4 is still rising for two of its three seeds (about 0.40 → 0.47 over the last 3M steps).
   - k=8 still explores heavily. Its exploration std is about 0.45 on every chunk position, against 0.23 for k=4.
     A 2k-dimensional action space with an equal step budget means fewer decisions to learn from: 1.25M
     decisions for k=8 vs. 10M for k=1.
   - k=1 has the opposite problem: its std has fallen to 0.06, so it has settled early on a weak policy and
     barely explores any more.
9. **Longer chunks are also cheaper to train.** For the same env-step budget, k=8 runs took 53 min on average
   vs. 124 min for k=1, because the network runs once per chunk instead of once per step. Runs landed on
   different node types, so these times are rough.

### PPO initialized from the demos

Can RL improve on behavior cloning, and does chunking matter there too?
- `rl/bc_pretrain.py` behavior-clones the PPO policy network on the demos, using state observations, with masked
  MSE on the next k actions (30k steps).
- `train_ppo.py --init` then fine-tunes it with PPO:
  - lr 1e-4
  - only the value function trains for the first 100k env steps; the policy stays frozen until then
  - exploration std reset to 0.08 (`--init_std`)
  - PPO updates stopped early at KL 0.02 (`--target_kl`)
- Everything else is as in the scratch runs: same reward, discounting and evaluation.
- **Grid**: k ∈ {1, 2, 4, 8} × seeds {0, 1, 2}, 2M env steps per run (`rl/plans/bcinit_grid.txt`,
  `rl/results_bcinit/`), 2.7 CPU node-hours in total.

**Results.** Mean ± SE across 3 seeds.
- "BC only" is the evaluation at step 0, before any PPO update.
- "After fine-tuning" is the mean of the last 3 evaluations (1.8M–2.0M steps).
- "Change" is after fine-tuning minus BC only, with a 95% t-interval over the 3 seeds.
- "Successes" counts successful evaluation episodes after the policy starts training, out of 2850.

| k | BC only | after fine-tuning | per seed | change | lowest coverage per seed | successes | scratch PPO at 2M |
|---|---|---|---|---|---|---|---|
| 1 | 0.28 ± 0.02 | 0.32 ± 0.09 | 0.51, 0.22, 0.25 | +0.04 [−0.33, +0.42] | 0.18, 0.14, 0.10 | 1 | 0.12 |
| 2 | 0.25 ± 0.01 | **0.40 ± 0.06** | 0.28, 0.42, 0.48 | +0.14 [−0.13, +0.42] | 0.15, 0.11, 0.18 | 3 | 0.15 |
| 4 | 0.26 ± 0.01 | 0.12 ± 0.03 | 0.09, 0.18, 0.10 | **−0.14 [−0.21, −0.07]** | 0.08, 0.13, 0.10 | 1 | 0.14 |
| 8 | 0.29 ± 0.00 | 0.21 ± 0.03 | 0.22, 0.27, 0.15 | −0.08 [−0.21, +0.05] | 0.20, 0.20, 0.12 | 10 | 0.16 |

Figures:
- `rl/figs/coverage_vs_steps_bcinit.png`: BC-initialized runs only, band = min–max over seeds. Use this one in
  the paper.
- `rl/figs/bcinit_vs_scratch_bcinit.png`: the same runs plus scratch PPO over the same steps (dashed).
- Table: `rl/summary_bcinit.csv`.

10. **BC on state observations is weak, and chunking barely changes it.**
    - Coverage is 0.25–0.29 for every k. Success is 0 for k ≤ 2, 0.007 for k=4 and 0.04 for k=8.
    - That is well below the image-based BC policies from the first part (0.56–0.69).
    - These policies see a single state with no velocity, and MSE averages over the different ways the
      demonstrators pushed the block.
11. **Fine-tuning from BC behaves in opposite ways for short and long chunks.**
    - **Short chunks (k = 1, 2) dip, then recover past BC.** Coverage drops to 0.10–0.18 within the first 0.5–0.8M
      steps on every seed, then climbs back. By 2M steps it is above BC for k=2 on all 3 seeds (best 0.48), and
      for k=1 on one seed (0.51).
    - **Long chunks (k = 4, 8) decline and do not recover.** Coverage briefly rises, then falls below BC for all
      6 runs. For k=4 the drop is significant on its own: −0.14 [−0.21, −0.07].
    - **Grouped:** the change for k ≤ 2 averages +0.09 and for k ≥ 4 averages −0.11. The difference, +0.20
      [+0.07, +0.34], p = 0.01 (Welch, 6 vs. 6 runs), comes from a grouping chosen after seeing the data, so it
      is descriptive.
    - **Starting from BC still helps at every k.** After 2M steps every BC-initialized setting is at or above
      scratch PPO at the same budget (0.12–0.16). Most of the 10M-step scratch grid's gains came later than 2M.
    - Neither approach produces real successes. Most of k=8's successes are its BC policy's own, in the first
      evaluations after the policy starts training.
12. **This reverses what chunking did for PPO from scratch (finding 7).** From scratch, longer chunks learned
    faster. Starting from BC, they made the policy worse. A plausible explanation, not tested here:
    - From scratch, the bottleneck is exploration and credit assignment over a long horizon. Chunks help both.
    - From BC, the policy already behaves reasonably, so progress depends on precise local improvements. With
      k=8 the policy outputs 16 numbers instead of 2. With the env-step budget per update held fixed, each
      update also sees only 512 decisions instead of 4096. Both make the policy-gradient estimate noisier, so
      updates drift away from the BC policy faster than the critic can guide them back.
    - The dip-and-recover pattern of k ≤ 2 looks like the usual "unlearning" at the start of RL fine-tuning, before
      the critic is accurate. The long-chunk runs may simply need longer than 2M steps to recover. That would
      need longer runs to check.
13. **A single seed would have given the opposite conclusion.** The 1M-step smoke test (k=1 and k=8, seed 0,
    `rl/results_bcinit_smoke_std08/`) showed k=8 improving from 0.30 to 0.46 while k=1 fell to 0.24. In the grid
    the same k=8 seed-0 setup continued to 2M ends at 0.22, the other k=8 seeds decline, and k=1 seed 0 ends at
    0.51. Evaluations of one run swing by ±0.1 from one 100k-step evaluation to the next, so single-seed curves
    are not reliable here. Figure: `rl/figs/bcinit_vs_scratch_smoke.png`.
14. **Two problems with fine-tuning from BC, found by the smoke tests and fixed in the code.**
    - **`reset_to_state` misplaces the block.** gym_pusht sets the block's position before its angle, so loading
      a stored demo state moves the block about 87 px. The demo final states reach 0.85 coverage as stored but
      0.15 after `reset_to_state`. BC trained on those inputs was no better than an untrained policy (0.16 / 0.09
      coverage for k=1 / k=8). `bc_pretrain.py` now uses the stored states directly.
    - **The exploration noise was too large.** The BC policy's own std of 0.22 (about 57 px per step) cuts the k=8
      BC policy's coverage from 0.27 to 0.09. PPO, which only learns from the noisy policy, then dragged the
      deterministic policy down: 0.30 → 0.21 in 200k steps. At std 0.08 the noisy BC policy covers 0.34.

### Caveats (RL)

- **3 seeds per k** with Welch intervals on 4–5 values. The k=4 vs. k=8 ordering in particular is not
  established.
- **Not converged.** The comparison is at a fixed 10M env-step budget. A larger budget could change the ranking,
  especially for k=8.
- **One set of hyperparameters** (SB3 defaults plus the real-time γ and λ above), tuned for no particular k.
  No entropy bonus, which may be why k=1 stopped exploring so early.
- **Reward is coverage only.** It gives no signal until the block overlaps the goal, and none for the agent
  being near the block. Reward shaping would likely help every k, but it would also change the task.
- **State observations**, unlike the image-based imitation results.
- **Demo-initialized runs: 3 seeds at 2M steps.** The long-chunk runs had not leveled off, so this budget may
  understate how well they eventually recover. The intervals for single k values are wide, except for k=4.
- **Fine-tuning settings were chosen after looking at results.** The exploration std (0.08) and KL limit were
  picked after the first smoke test collapsed, using the same 50 evaluation start states. They were set once
  for all k, not tuned per k, but they were not fixed in advance either. A std or learning rate scaled with the
  action dimension (2k) might treat long chunks more fairly.
