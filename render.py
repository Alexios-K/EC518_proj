"""Render one PushT rollout off-screen for slides: GIF + filmstrip PNG + first frame.

  python render.py --ckpt ckpt/k8_s0.pt --m 8 --seed 100006 --tag k8_m8
"""
import argparse, os
import numpy as np
import torch
import imageio
import gymnasium as gym
import gym_pusht  # noqa: F401
from PIL import Image, ImageDraw, ImageFont

from common import Policy, MinMax, IMG, CROP

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--m", type=int, default=None, help="actions executed per query (default k)")
p.add_argument("--seed", type=int, default=100006)
p.add_argument("--tag", required=True)
p.add_argument("--out", default="figs")
p.add_argument("--strip", type=int, default=6, help="frames in the filmstrip")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
k = ck["k"]; m = args.m or k
model = Policy(k).eval(); model.load_state_dict(ck["ema"])
s_norm, a_norm = MinMax(**ck["s_norm"]), MinMax(**ck["a_norm"])
c0 = (IMG - CROP) // 2

env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
obs, info = env.reset(seed=args.seed)
frames, queue, done, t = [env.render()], [], False, 0
while not done:
    if not queue:
        with torch.no_grad():
            im = torch.from_numpy(obs["pixels"]).permute(2, 0, 1)[None, :, c0:c0 + CROP, c0:c0 + CROP].float() / 255
            pos = s_norm.norm(torch.as_tensor(obs["agent_pos"], dtype=torch.float32)[None])
            queue = list(a_norm.unnorm(model(im, pos)[0]).clamp(0, 512).numpy()[:m])
    obs, r, term, trunc, info = env.step(queue.pop(0).astype(np.float32))
    frames.append(env.render()); t += 1; done = term or trunc

label = f"{args.tag}  seed {args.seed}  coverage {info['coverage']:.2f}  {'SUCCESS' if info['is_success'] else 'fail'}"
print(label, f"steps={t}", f"frame={frames[0].shape}")

imageio.mimsave(f"{args.out}/{args.tag}_s{args.seed}.gif", frames[::2], duration=1 / 15, loop=0)
Image.fromarray(frames[0]).save(f"{args.out}/{args.tag}_s{args.seed}_start.png")
idx = np.linspace(0, len(frames) - 1, args.strip).round().astype(int)
H, W = frames[0].shape[:2]; pad = 8
strip = Image.new("RGB", (args.strip * W + (args.strip - 1) * pad, H + 70), "white")
d = ImageDraw.Draw(strip); font = ImageFont.load_default(size=40)
for j, i in enumerate(idx):
    strip.paste(Image.fromarray(frames[i]), (j * (W + pad), 70))
    d.text((j * (W + pad) + 10, 12), f"t={i}", fill="black", font=font)
d.text((strip.width - d.textlength(label, font=font) - 10, 12), label, fill="black", font=font)
strip.save(f"{args.out}/{args.tag}_s{args.seed}_strip.png")
