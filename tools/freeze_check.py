"""How often does a FAILED episode end with the agent frozen? frozen = agent moved < 5 px over the last 100 steps.
Re-runs every failed start state of the given configs on CPU (no video). Usage: python tools/freeze_check.py k1_s0:1 ..."""
import json, sys
import numpy as np, torch, gymnasium as gym, gym_pusht  # noqa
sys.path.insert(0, "."); from common import Policy, MinMax, IMG, CROP
c0 = (IMG - CROP) // 2; out = {}
for cfg in sys.argv[1:]:
    stem, m = cfg.split(":"); m = int(m)
    ck = torch.load(f"ckpt/{stem}.pt", map_location="cpu", weights_only=False)
    net = Policy(ck["k"]).eval(); net.load_state_dict(ck["ema"]); sn, an = MinMax(**ck["s_norm"]), MinMax(**ck["a_norm"])
    fails = [e for e in json.load(open(f"results/episodes/{stem}__m{m}__ema.json"))["per_episode"] if not e["success"]]
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos"); n_frozen = n_frozen_far = 0
    for e in fails:
        obs, info = env.reset(seed=e["seed"]); q, pos, done = [], [], False
        while not done:
            if not q:
                with torch.no_grad():
                    im = torch.from_numpy(obs["pixels"]).permute(2, 0, 1)[None, :, c0:c0+CROP, c0:c0+CROP].float() / 255
                    q = list(an.unnorm(net(im, sn.norm(torch.as_tensor(obs["agent_pos"], dtype=torch.float32)[None]))[0]).clamp(0, 512).numpy()[:m])
            obs, r, te, tr, info = env.step(q.pop(0).astype(np.float32)); pos.append(info["pos_agent"]); done = te or tr
        pos = np.array(pos); path = np.linalg.norm(np.diff(pos[-100:], axis=0), axis=1).sum()
        if path < 5: n_frozen += 1
    out[cfg] = {"failed": len(fails), "frozen_last100": n_frozen, "frac": round(n_frozen / len(fails), 3)}
    print(cfg, out[cfg], flush=True)
json.dump(out, open("results/freeze_check.json", "w"), indent=1)
