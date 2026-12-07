"""Pool seeds -> summary.csv, figures (a)-(c), and the paired k=8,m=1 vs k=1 comparison.

  python analyze.py            # reads results.csv + results/episodes/*.json, writes summary.csv, paired.json, figs/

Uncertainty: "se" columns are the standard error ACROSS TRAINING SEEDS (std ddof=1 / sqrt(n_seeds)).
For the Diffusion Policy reference (one pretrained model) the se is across the 50 episodes instead (se_over column).
At k=1 the modes m=1, m=k and ensembling are the same policy, so the k=1 point is shared by every line in fig (a).
"""
import glob, json, math, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPISODES, SEED0 = 50, 100_000
FIG = "figs"; os.makedirs(FIG, exist_ok=True)
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
COL = {"m=1": "#0072B2", "m=k": "#E69F00", "ensemble": "#009E73", "m=4": "#CC79A7"}
LAB = {"m=1": "m=1 (re-plan every step)", "m=k": "m=k (execute full chunk)", "ensemble": "temporal ensemble",
       "m=4": "m=4"}

# ---------------- load ----------------
df = pd.read_csv("results.csv")
key = ["ckpt", "mode", "weights", "seed0", "episodes"]
df = df.drop_duplicates(key, keep="last")
df = df[(df.episodes == EPISODES) & (df.seed0 == SEED0)]
dp = df[df.weights == "pretrained"]
ours = df[df.weights == "ema"].copy()
ours["k"] = ours.k.astype(int); ours["train_seed"] = ours.train_seed.astype(int)


def mode_group(r):
    if r["mode"] == "ensemble": return "ensemble"
    m = int(r["mode"].split("=")[1])
    if m == 1: return "m=1"
    if m == r["k"]: return "m=k"
    return f"m={m}"


ours["mode_g"] = ours.apply(mode_group, axis=1)
ours.loc[ours.k == 1, "mode_g"] = "m=1"          # k=1: all modes coincide

# ---------------- summary.csv ----------------
def se(x):
    x = np.asarray(x, float)
    return float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else float("nan")


rows = []
for (k, mg), g in ours.groupby(["k", "mode_g"]):
    rows.append({"policy": "BC-chunk", "k": k, "mode": mg, "n_seeds": len(g),
                 "seeds": " ".join(map(str, sorted(g.train_seed))), "se_over": "seeds",
                 "success_mean": g.success_rate.mean(), "success_se": se(g.success_rate),
                 "final_cov_mean": g.mean_final_coverage.mean(), "final_cov_se": se(g.mean_final_coverage),
                 "max_cov_mean": g.mean_max_coverage.mean(), "max_cov_se": se(g.mean_max_coverage),
                 "ms_per_call": g.ms_per_call.mean(), "calls_per_episode": g.calls_per_episode.mean()})
dp_row = None
if len(dp):
    r = dp.iloc[-1]
    ep = json.load(open("results/episodes/diffusion_pusht__dp__pretrained.json"))["per_episode"]
    s = np.array([e["success"] for e in ep], float); c = np.array([e["final_cov"] for e in ep])
    mc = np.array([e["max_cov"] for e in ep])
    dp_row = {"policy": "DiffusionPolicy (lerobot/diffusion_pusht)", "k": int(r.k), "mode": r["mode"], "n_seeds": 1,
              "seeds": "pretrained", "se_over": "episodes",
              "success_mean": s.mean(), "success_se": se(s), "final_cov_mean": c.mean(), "final_cov_se": se(c),
              "max_cov_mean": mc.mean(), "max_cov_se": se(mc),
              "ms_per_call": r.ms_per_call, "calls_per_episode": r.calls_per_episode}
    rows.append(dp_row)
summ = pd.DataFrame(rows)
summ.round(4).to_csv("summary.csv", index=False)
print(summ.round(3).to_string(index=False))


def get(k, mg):
    q = summ[(summ.policy == "BC-chunk") & (summ.k == k) & (summ["mode"] == mg)]
    return q.iloc[0] if len(q) else None


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{FIG}/{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig); print("wrote", f"{FIG}/{name}.png/.pdf")


def style(ax):
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=0.3, lw=0.6)


# ---------------- (a) metric vs k ----------------
ks = sorted(summ[summ.policy == "BC-chunk"].k.unique())
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, (met, name) in zip(axes, [("success", "Success rate"), ("final_cov", "Mean final coverage")]):
    for j, mg in enumerate(["m=1", "m=k", "ensemble"]):
        pts = [(k, get(k, "m=1" if k == 1 else mg)) for k in ks]
        pts = [(k, r) for k, r in pts if r is not None]
        if not pts: continue
        x = np.array([k for k, _ in pts]) * (1 + 0.03 * (j - 1))          # small dodge so error bars don't overlap
        y = np.array([r[f"{met}_mean"] for _, r in pts]); e = np.array([r[f"{met}_se"] for _, r in pts])
        ax.errorbar(x, y, yerr=np.nan_to_num(e), color=COL[mg], marker="o", ms=5, lw=1.8, capsize=3, label=LAB[mg])
    if dp_row:
        ax.axhline(dp_row[f"{met}_mean"], color="0.25", ls="--", lw=1.3, label="Diffusion Policy (pretrained)")
    ax.set_xscale("log", base=2); ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("chunk length k"); ax.set_ylabel(name); ax.set_ylim(0, 1); style(ax)
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.suptitle("PushT: chunk length vs. performance (mean ± SE over training seeds, 50 episodes each)", fontsize=10)
save(fig, "a_metric_vs_k")

# ---------------- (b) k=1 vs k=8 bars ----------------
bars = [("k=1", 1, "m=1"), ("k=8\nm=1", 8, "m=1"), ("k=8\nm=4", 8, "m=4"), ("k=8\nm=8", 8, "m=k"),
        ("k=8\nensemble", 8, "ensemble")]
bars = [(lab, k, mg, get(k, mg)) for lab, k, mg in bars if get(k, mg) is not None]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, (met, col, name) in zip(axes, [("success", "success_rate", "Success rate"),
                                        ("final_cov", "mean_final_coverage", "Mean final coverage")]):
    for i, (lab, k, mg, r) in enumerate(bars):
        c = "0.6" if k == 1 else COL[mg]
        ax.bar(i, r[f"{met}_mean"], yerr=np.nan_to_num(r[f"{met}_se"]), color=c, width=0.65, capsize=4,
               edgecolor="none")
        pts = ours[(ours.k == k) & (ours.mode_g == mg)][col].values          # individual seeds
        ax.scatter(i + np.linspace(-0.12, 0.12, len(pts)), pts, s=14, color="k", zorder=3)
    ax.set_xticks(range(len(bars))); ax.set_xticklabels([b[0] for b in bars], fontsize=9)
    ax.set_ylabel(name); ax.set_ylim(0, 1); style(ax)
fig.suptitle("k=1 vs k=8 by execution mode (bar = mean ± SE over seeds, dots = individual seeds)", fontsize=10)
save(fig, "b_k1_vs_k8")

# ---------------- (c) calls/episode vs success ----------------
fig, ax = plt.subplots(figsize=(7.2, 4.6))
pts = []
for _, r in summ[summ.policy == "BC-chunk"].iterrows():
    ax.errorbar(r.calls_per_episode, r.success_mean, yerr=np.nan_to_num(r.success_se), fmt="o",
                color=COL.get(r["mode"], "0.5") if r.k > 1 else "0.4", ms=6, capsize=3)
    ml = f"m={r.k}" if r["mode"] == "m=k" else r["mode"]
    pts.append((r.calls_per_episode, r.success_mean, f"k={r.k}" + ("" if r.k == 1 else f", {ml}")))
# points re-planning (almost) every step pile up at ~250-300 calls: stack their labels in a column to the right
# with leader lines; label the rest next to the point
crowd = sorted([p for p in pts if p[0] > 200], key=lambda p: p[1])
lab_y, last = [], -1.0
for _, y, _ in crowd:
    last = max(y, last + 0.045); lab_y.append(last)
shift = (lab_y[-1] - 0.95) if lab_y and lab_y[-1] > 0.95 else 0
for (x, y, t), ly in zip(crowd, lab_y):
    ax.annotate(t, (x, y), xytext=(420, ly - shift), textcoords="data", fontsize=7, color="0.25", va="center",
                arrowprops=dict(arrowstyle="-", color="0.6", lw=0.5))
for x, y, t in pts:
    if x <= 200:
        ax.annotate(t, (x, y), textcoords="offset points", xytext=(6, 4), fontsize=7, color="0.25")
if dp_row:
    ax.errorbar(dp_row["calls_per_episode"], dp_row["success_mean"], yerr=dp_row["success_se"], fmt="s",
                color="k", ms=7, capsize=3)
    ax.annotate("Diffusion Policy (pretrained)", (dp_row["calls_per_episode"], dp_row["success_mean"]),
                textcoords="offset points", xytext=(6, 4), fontsize=7)
for mg in ["m=1", "m=k", "ensemble", "m=4"]:
    ax.scatter([], [], color=COL[mg], label=LAB[mg])
ax.scatter([], [], color="0.4", label="k=1 (all modes identical)")
ax.set_xscale("log"); ax.set_xlim(7, 900)
ax.set_xlabel("network calls per episode (log)"); ax.set_ylabel("success rate")
ax.set_ylim(0, 1); style(ax); ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("Compute (calls/episode) vs. success (mean ± SE over seeds)", fontsize=10)
save(fig, "c_calls_vs_success")

# ---------------- paired comparison: k=8 m=1 vs k=1 ----------------
def load_eps(ckpt, mode):
    f = f"results/episodes/{ckpt}__{mode}__ema.json"
    return json.load(open(f))["per_episode"] if os.path.exists(f) else None


pairs = {}
for s in sorted(ours.train_seed.unique()):
    a, b = load_eps(f"k8_s{s}", "m1"), load_eps(f"k1_s{s}", "m1")
    if a and b:
        assert [e["seed"] for e in a] == [e["seed"] for e in b]
        pairs[int(s)] = (a, b)
out = {"n_seed_pairs": len(pairs), "seeds": list(pairs)}
if pairs:
    def arr(eps, f): return np.array([e[f] for e in eps], float)
    for met in ["success", "final_cov"]:
        d = np.array([arr(a, met).mean() - arr(b, met).mean() for a, b in pairs.values()])
        n = len(d); m = d.mean(); s_ = se(d)
        res = {"per_seed_diff": d.round(4).tolist(), "mean_diff": round(m, 4), "se": round(s_, 4),
               "n_positive": int((d > 0).sum())}
        if n >= 2:
            res["ci95_t"] = [round(m - T975[n - 1] * s_, 4), round(m + T975[n - 1] * s_, 4)]
            res["t_stat"] = round(m / s_, 3) if s_ > 0 else None
        # hierarchical bootstrap: resample seeds, then start states (paired across the two policies)
        rng = np.random.default_rng(0); A = np.stack([arr(a, met) for a, _ in pairs.values()])
        B = np.stack([arr(b, met) for _, b in pairs.values()]); boots = []
        for _ in range(10000):
            si = rng.integers(0, n, n); ei = rng.integers(0, A.shape[1], (n, A.shape[1]))
            boots.append((A[si[:, None], ei] - B[si[:, None], ei]).mean())
        res["ci95_hier_bootstrap"] = [round(float(np.percentile(boots, 2.5)), 4),
                                      round(float(np.percentile(boots, 97.5)), 4)]
        out[met] = res
    # episode-level McNemar on success, pooled over seeds (conditional on these trained models)
    b01 = sum(int(not x["success"] and y["success"]) for a, b in pairs.values() for x, y in zip(a, b))
    b10 = sum(int(x["success"] and not y["success"]) for a, b in pairs.values() for x, y in zip(a, b))
    nd = b01 + b10
    p = min(1.0, 2 * sum(math.comb(nd, i) for i in range(0, min(b01, b10) + 1)) / 2 ** nd) if nd else 1.0
    out["mcnemar_success"] = {"k8m1_only": b10, "k1_only": b01, "p_two_sided_exact": round(p, 4),
                              "note": "pools episodes across seeds; ignores seed-to-seed variance"}
def _clean(o):
    if isinstance(o, dict): return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list): return [_clean(v) for v in o]
    return None if isinstance(o, float) and math.isnan(o) else o


out = _clean(out)
json.dump(out, open("paired.json", "w"), indent=1)
print("\nPaired k=8,m=1 minus k=1:\n" + json.dumps(out, indent=1))
