"""BC-initialized PPO vs. PPO from scratch: evaluation coverage and success vs. env steps.

  python rl/plot_bcinit.py                                                  # smoke test (k=1, k=8, seed 0)
  python rl/plot_bcinit.py --results rl/results_bcinit --tag bcinit         # the grid, once (partly) finished

Solid = BC init + PPO fine-tuning (step 0 = the BC policy alone); dashed = PPO from scratch (rl/results_10M) over
the same step range. Line = mean over seeds, band = min..max over seeds (drawn only when there are >= 2 seeds).
Steps are snapped to the 100k evaluation grid. The policy is frozen (critic warm-up) for the first 100k steps.
Writes rl/figs/bcinit_vs_scratch_<tag>.{png,pdf}.
"""
import argparse, glob, os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--results", default="rl/results_bcinit_smoke_std08")
p.add_argument("--scratch", default="rl/results_10M")
p.add_argument("--tag", default="smoke")
p.add_argument("--every", type=int, default=100_000)
args = p.parse_args()
COL = {1: "#0072B2", 2: "#009E73", 4: "#E69F00", 8: "#CC79A7", 16: "#D55E00"}   # same as rl/plot.py


def load(root):
    rows = []
    for f in glob.glob(f"{root}/k*_s*/eval.csv"):
        k, s = map(int, re.search(r"k(\d+)_s(\d+)", f).groups())
        d = pd.read_csv(f)
        if d.empty: continue
        d["k"], d["seed"] = k, s
        d["step"] = (d.env_steps / args.every).round().astype(int) * args.every
        rows.append(d)
    if not rows: raise SystemExit(f"no eval.csv under {root}")
    return pd.concat(rows)


ft, sc = load(args.results), load(args.scratch)
ks = sorted(ft.k.unique())
xmax = ft.step.max()
sc = sc[sc.k.isin(ks) & (sc.step <= xmax)]


def agg(df, col):
    return df.groupby(["k", "step"])[col].agg(["mean", "min", "max", "count"]).reset_index()


fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
panels = [("mean_final_coverage", "Mean final coverage (50 fixed starts)", 1.0),
          ("success_rate", "Success rate", 0.2)]
for ax, (col, name, ymax) in zip(axes, panels):
    ends = []
    for k in ks:
        for df, ls, lab in [(sc, "--", "scratch"), (ft, "-", "BC init")]:
            d = agg(df[df.k == k], col)
            if d.empty: continue
            x = d.step / 1e6
            ax.plot(x, d["mean"], color=COL.get(k, "0.4"), lw=2, ls=ls,
                    label=f"k={k}, {lab} (n={df[df.k == k].seed.nunique()})")
            if d["count"].max() >= 2:
                ax.fill_between(x, d["min"], d["max"], color=COL.get(k, "0.4"), alpha=0.15, lw=0)
            if col == "mean_final_coverage":   # direct label at the line end (placed below, de-overlapped)
                ends.append([d["mean"].iloc[-1], x.iloc[-1], f"k={k} {lab}"])
    ends.sort()
    for i in range(1, len(ends)):                     # keep labels >= 0.045 apart vertically
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.045)
    for y, x1, txt in ends:
        ax.annotate(txt, (x1, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color="0.2")
    ax.axvline(0.1, color="0.5", lw=0.8, ls=":")
    ax.set_xlabel("environment steps (millions)"); ax.set_ylabel(name); ax.set_ylim(0, ymax)
    ax.set_xlim(0, xmax / 1e6 * (1.22 if col == "mean_final_coverage" else 1.02))
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=0.3, lw=0.6)
axes[0].text(0.105, 0.97, "policy unfrozen", transform=axes[0].get_xaxis_transform(), fontsize=7.5,
             color="0.4", va="top")
axes[1].legend(frameon=False, fontsize=8, loc="upper left")
fig.suptitle("PPO fine-tuning from BC (solid) vs. PPO from scratch (dashed); step 0 of solid = BC policy alone",
             fontsize=10)
os.makedirs("rl/figs", exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(f"rl/figs/bcinit_vs_scratch_{args.tag}.{ext}", dpi=200, bbox_inches="tight")
print(f"wrote rl/figs/bcinit_vs_scratch_{args.tag}.png/.pdf")
last = agg(ft, "mean_final_coverage").sort_values("step").groupby("k").tail(1)
print(last.rename(columns={"mean": "cov_mean", "count": "n_seeds"}).round(3).to_string(index=False))
