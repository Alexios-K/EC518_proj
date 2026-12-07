"""Behavior cloning on PushT with action chunking.

Observation: current 96x96 image (random 84 crop) + agent (x, y).  Output: next k actions.
Loss: L1 on normalized actions, averaged over the valid (non-padded) entries of the chunk.

Everything except --k is held fixed (steps, optimizer, LR schedule, EMA, batch size, seed). The batch-index
and crop RNG stream doesn't depend on k, so every k sees the same samples in the same order.
"""
import argparse, copy, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
import zarr

from common import Policy, MinMax, IMG, CROP

p = argparse.ArgumentParser()
p.add_argument("--k", type=int, required=True, help="action chunk length")
p.add_argument("--steps", type=int, default=50_000)
p.add_argument("--bs", type=int, default=256)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--wd", type=float, default=1e-6)
p.add_argument("--warmup", type=int, default=500)
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--data", default="data/pusht/pusht_cchi_v7_replay.zarr")
p.add_argument("--out", default=None)
p.add_argument("--log_every", type=int, default=500)
args = p.parse_args()
args.out = args.out or f"ckpt/k{args.k}_s{args.seed}.pt"
os.makedirs(os.path.dirname(args.out), exist_ok=True)

torch.manual_seed(args.seed); np.random.seed(args.seed)
torch.backends.cudnn.benchmark = False
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device={dev} args={vars(args)}", flush=True)

# ---------------- data (all of it fits on the GPU: 25.6k x 96x96x3 uint8 ~ 0.7 GB) ----------------
z = zarr.open(args.data, "r")
img = torch.from_numpy(z["data/img"][:].astype(np.uint8)).permute(0, 3, 1, 2).contiguous().to(dev)  # N,3,96,96
state = torch.from_numpy(z["data/state"][:, :2].astype(np.float32))                                # agent pos
action = torch.from_numpy(z["data/action"][:].astype(np.float32))
ends = z["meta/episode_ends"][:]
N = len(action)
ep_end = np.repeat(ends, np.diff(ends, prepend=0))           # exclusive end index of each step's episode
ep_end = torch.from_numpy(ep_end).long()
print(f"{len(ends)} episodes, {N} steps", flush=True)

s_norm = MinMax(state.min(0).values, state.max(0).values)
a_norm = MinMax(action.min(0).values, action.max(0).values)
pos_n = s_norm.norm(state).to(dev)
act_n = a_norm.norm(action).to(dev)
ep_end = ep_end.to(dev)

# chunk targets: indices t..t+k-1, clamped to the episode's last step (padding), mask = inside episode
offs = torch.arange(args.k, device=dev)


def get_batch(idx, gen):
    B = len(idx)
    tgt = idx[:, None] + offs[None]                           # B,k
    mask = (tgt < ep_end[idx, None]).float()                  # B,k
    tgt = torch.minimum(tgt, ep_end[idx, None] - 1)           # pad with last action (masked out anyway)
    a = act_n[tgt]                                            # B,k,2
    # per-sample random crop CROPxCROP
    oy = torch.randint(0, IMG - CROP + 1, (B,), device=dev, generator=gen)
    ox = torch.randint(0, IMG - CROP + 1, (B,), device=dev, generator=gen)
    r = torch.arange(CROP, device=dev)
    ys = (oy[:, None] + r)[:, :, None]                        # B,C,1
    xs = (ox[:, None] + r)[:, None, :]                        # B,1,C
    im = img[idx]                                             # B,3,96,96
    im = im[torch.arange(B, device=dev)[:, None, None], :, ys, xs]   # B,C,C,3
    im = im.permute(0, 3, 1, 2).float() / 255.0
    return im, pos_n[idx], a, mask


# ---------------- model / optim ----------------
model = Policy(args.k).to(dev)
ema = copy.deepcopy(model).eval().requires_grad_(False)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)

gen = torch.Generator(device=dev); gen.manual_seed(args.seed)
t0 = time.time(); run = {"loss": 0.0, "loss_a0": 0.0}; log = []
for step in range(1, args.steps + 1):
    idx = torch.randint(0, N, (args.bs,), device=dev, generator=gen)
    im, pos, a, mask = get_batch(idx, gen)
    pred = model(im, pos)
    err = (pred - a).abs().mean(-1)                           # B,k  (mean over x,y)
    loss = (err * mask).sum() / mask.sum()                    # average over valid chunk entries
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step(); sched.step()
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.lerp_(pm, 1 - args.ema)
    run["loss"] += loss.item(); run["loss_a0"] += err[:, 0].mean().item()   # a0 = first action, comparable across k
    if step % args.log_every == 0:
        row = {"step": step, **{kk: v / args.log_every for kk, v in run.items()},
               "lr": sched.get_last_lr()[0], "min": (time.time() - t0) / 60}
        log.append(row); run = {kk: 0.0 for kk in run}
        print(json.dumps(row), flush=True)

torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "k": args.k, "args": vars(args),
            "s_norm": s_norm.state_dict(), "a_norm": a_norm.state_dict(), "log": log}, args.out)
print(f"saved {args.out}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
