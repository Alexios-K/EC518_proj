"""Step 5: re-run failed evaluation episodes, save videos, and sort each failure into a rough category.

  python failures.py --config k1_s0:1 --config k8_s0:8 --config k32_s0:32 --n 5

For each config (checkpoint stem : m) the first N failed start states are taken from
results/episodes/<ckpt>__m<m>__ema.json, re-rolled out (same seed, same policy, deterministic), and saved to
failures/<ckpt>_m<m>/seed<S>.mp4 (+ a 6-frame filmstrip PNG). A re-run whose outcome differs from the
logged one (possible if CPU and GPU float results differ) is reported and replaced by the next failure.

Categories (heuristic, applied in this order; check them against the filmstrips):
  overshoot   coverage got high (max >= 0.80) and was then lost (final <= max - 0.15)
  wrong_side  the block ends clearly farther from the goal pose than it started
              (pose error = position/100px + angle in rad grows by > 0.5): it was pushed the wrong way
  stuck       block essentially motionless over the last 100 steps (< 15 px and < 0.15 rad)
  other       none of the above (e.g. slow progress, ends near but under the 0.95 threshold)
"""
import argparse, csv, json, os
import numpy as np
import torch
import imageio
import gymnasium as gym
import gym_pusht  # noqa: F401
from PIL import Image, ImageDraw, ImageFont

from common import Policy, MinMax, IMG, CROP

p = argparse.ArgumentParser()
p.add_argument("--config", action="append", required=True, help="ckpt_stem:m, e.g. k8_s0:8")
p.add_argument("--n", type=int, default=5)
p.add_argument("--out", default="failures")
args = p.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
c0 = (IMG - CROP) // 2
font = ImageFont.load_default(size=36)


def angdiff(a, b):
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def rollout(model, k, m, s_norm, a_norm, seed):
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
    obs, info = env.reset(seed=seed)
    tr = {"agent": [], "block": [], "cov": [], "contacts": []}; frames = [env.render()]; queue = []
    goal = np.array(info["goal_pose"]); done = False
    while not done:
        if not queue:
            with torch.no_grad():
                im = torch.from_numpy(obs["pixels"]).to(dev).permute(2, 0, 1)[None, :, c0:c0 + CROP, c0:c0 + CROP].float() / 255
                pos = s_norm.norm(torch.as_tensor(obs["agent_pos"], dtype=torch.float32, device=dev)[None])
                queue = list(a_norm.unnorm(model(im, pos)[0]).clamp(0, 512).cpu().numpy()[:m])
        obs, r, term, trunc, info = env.step(queue.pop(0).astype(np.float32))
        tr["agent"].append(info["pos_agent"]); tr["block"].append(info["block_pose"])
        tr["cov"].append(info["coverage"]); tr["contacts"].append(info["n_contacts"])
        frames.append(env.render()); done = term or trunc
    env.close()
    return {kk: np.array(v) for kk, v in tr.items()}, frames, goal, bool(info["is_success"])


def categorize(tr, goal):
    cov, blk = tr["cov"], tr["block"]
    mx, fin = cov.max(), cov[-1]
    last = blk[-100:]
    moved = np.linalg.norm(last[-1, :2] - last[0, :2]); turned = angdiff(last[-1, 2], last[0, 2])
    err = np.linalg.norm(blk[:, :2] - goal[:2], axis=1) / 100 + angdiff(blk[:, 2], goal[2])   # pose error
    de = np.diff(err, prepend=err[0])
    contact = tr["contacts"] > 0
    push_net = float(de[contact].sum()) if contact.any() else 0.0
    metrics = {"max_cov": round(float(mx), 3), "final_cov": round(float(fin), 3),
               "block_move_last100_px": round(float(moved), 1), "block_turn_last100_rad": round(float(turned), 3),
               "contact_frac": round(float(contact.mean()), 3), "net_err_change_in_contact": round(push_net, 3),
               "final_pos_err_px": round(float(np.linalg.norm(blk[-1, :2] - goal[:2])), 1),
               "final_ang_err_rad": round(float(angdiff(blk[-1, 2], goal[2])), 3),
               "pose_err_start": round(float(err[0]), 3), "pose_err_end": round(float(err[-1]), 3)}
    if mx >= 0.80 and fin <= mx - 0.15: cat = "overshoot"
    elif err[-1] > err[0] + 0.5: cat = "wrong_side"
    elif moved < 15 and turned < 0.15: cat = "stuck"
    else: cat = "other"
    return cat, metrics


def strip(frames, label, path, n=6):
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    sm = [Image.fromarray(frames[i]).resize((340, 340)) for i in idx]
    W = 340; pad = 6
    im = Image.new("RGB", (n * W + (n - 1) * pad, W + 104), "white"); d = ImageDraw.Draw(im)
    d.text((6, 6), label, fill="black", font=font)
    for j, (i, f) in enumerate(zip(idx, sm)):
        im.paste(f, (j * (W + pad), 104)); d.text((j * (W + pad) + 6, 56), f"t={i}", fill="black", font=font)
    im.save(path)


rows = []
for cfg in args.config:
    stem, m = cfg.split(":"); m = int(m)
    ck = torch.load(f"ckpt/{stem}.pt", map_location="cpu", weights_only=False); k = ck["k"]
    model = Policy(k).to(dev).eval(); model.load_state_dict(ck["ema"])
    s_norm, a_norm = MinMax(**ck["s_norm"]).to(dev), MinMax(**ck["a_norm"]).to(dev)
    eps = json.load(open(f"results/episodes/{stem}__m{m}__ema.json"))["per_episode"]
    failed = [e for e in eps if not e["success"]]
    od = os.path.join(args.out, f"{stem}_m{m}"); os.makedirs(od, exist_ok=True)
    print(f"{stem} m={m}: {len(failed)} failed episodes logged", flush=True)
    done_n = 0
    for e in failed:
        if done_n == args.n: break
        tr, frames, goal, succ = rollout(model, k, m, s_norm, a_norm, e["seed"])
        if succ or abs(tr["cov"][-1] - e["final_cov"]) > 0.01:
            print(f"  seed {e['seed']}: re-run differs from eval log (success={succ}, final_cov="
                  f"{tr['cov'][-1]:.3f} vs {e['final_cov']:.3f}) -> skipped", flush=True)
            continue
        cat, met = categorize(tr, goal)
        base = os.path.join(od, f"seed{e['seed']}")
        imageio.mimsave(base + ".mp4", frames, fps=20, macro_block_size=8)
        strip(frames, f"{stem} m={m} seed {e['seed']}  cov {met['final_cov']:.2f}  [{cat}]", base + "_strip.png")
        rows.append({"config": f"{stem}_m{m}", "k": k, "m": m, "seed": e["seed"], "category": cat,
                     "video": base + ".mp4", "strip": base + "_strip.png", **met})
        print(f"  seed {e['seed']}: {cat:10s} {met}", flush=True); done_n += 1

with open(os.path.join(args.out, "failures.csv"), "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
cats = ["stuck", "wrong_side", "overshoot", "other"]
print("\ncounts (heuristic):\n" + f"{'config':14s}" + "".join(f"{c:>12s}" for c in cats))
for cfg in dict.fromkeys(r["config"] for r in rows):
    print(f"{cfg:14s}" + "".join(f"{sum(r['config'] == cfg and r['category'] == c for r in rows):12d}" for c in cats))
