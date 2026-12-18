"""Learning curves: eval coverage (and success) vs. env steps, one line per k, band = spread across seeds.

  python rl/plot.py                      # rl/results  -> rl/figs/coverage_vs_steps.{png,pdf}, rl/summary.csv
  python rl/plot.py --results rl/results_smoke --tag smoke

Line = mean over seeds; band = min..max over seeds (with 3 seeds this is the full spread).
Runs overshoot the eval schedule by < one chunk per env, so steps are snapped to the 100k grid.
"""
import argparse, glob, os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--results", default="rl/results")
p.add_argument("--tag", default="")
p.add_argument("--every", type=int, default=100_000)
args = p.parse_args()
figdir = "rl/figs"; os.makedirs(figdir, exist_ok=True)
sfx = f"_{args.tag}" if args.tag else ""
COL = {1: "#0072B2", 2: "#009E73", 4: "#E69F00", 8: "#CC79A7", 16: "#D55E00"}

rows = []
for f in glob.glob(f"{args.results}/k*_s*/eval.csv"):
    k, s = map(int, re.search(r"k(\d+)_s(\d+)", f).groups())
    d = pd.read_csv(f); d["k"], d["seed"] = k, s
    d["step"] = (d.env_steps / args.every).round().astype(int) * args.every
    rows.append(d)
if not rows: raise SystemExit(f"no eval.csv under {args.results}")
df = pd.concat(rows)

g = df.groupby(["k", "step"])
summ = g.agg(n_seeds=("seed", "nunique"),
             cov_mean=("mean_final_coverage", "mean"), cov_min=("mean_final_coverage", "min"),
             cov_max=("mean_final_coverage", "max"), cov_sd=("mean_final_coverage", "std"),
             succ_mean=("success_rate", "mean"), succ_min=("success_rate", "min"),
             succ_max=("success_rate", "max"), maxcov_mean=("mean_max_coverage", "mean"),
             minutes=("minutes", "mean")).reset_index()
summ.round(4).to_csv(f"rl/summary{sfx}.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
for ax, (m, name) in zip(axes, [("cov", "Mean final coverage (50 fixed starts)"), ("succ", "Success rate")]):
    for k, d in summ.groupby("k"):
        x = d.step / 1e6
        ax.plot(x, d[f"{m}_mean"], color=COL.get(k, "0.4"), lw=1.8, label=f"k={k} (n={d.n_seeds.max()})")
        ax.fill_between(x, d[f"{m}_min"], d[f"{m}_max"], color=COL.get(k, "0.4"), alpha=0.18, lw=0)
    ax.set_xlabel("environment steps (millions)"); ax.set_ylabel(name); ax.set_ylim(0, 1)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=0.3, lw=0.6)
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.suptitle("PPO on PushT (state obs) with action chunks: line = mean over seeds, band = min-max across seeds",
             fontsize=10)
for ext in ("png", "pdf"):
    fig.savefig(f"{figdir}/coverage_vs_steps{sfx}.{ext}", dpi=200, bbox_inches="tight")
print(f"wrote {figdir}/coverage_vs_steps{sfx}.png/.pdf and rl/summary{sfx}.csv")
last = summ.sort_values("step").groupby("k").tail(1)
print(last[["k", "step", "n_seeds", "cov_mean", "cov_min", "cov_max", "succ_mean", "minutes"]].round(3).to_string(index=False))
