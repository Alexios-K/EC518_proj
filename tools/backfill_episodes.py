"""One-off: rebuild results/episodes/*.json for runs evaluated before eval.py saved per-episode data,
by parsing the job logs (each eval prints one 'ep ...' line per episode, then its summary dict)."""
import ast, glob, json, os, re, sys
out = "results/episodes"; os.makedirs(out, exist_ok=True)
pat = re.compile(r"ep\s+(\d+) seed (\d+): success=(\w+) final_cov=([\d.]+) max_cov=([\d.]+) len=(\d+) calls=(\d+)")
for log in sorted(glob.glob("logs/pusht_bc_*.log")):
    eps = []
    for line in open(log):
        m = pat.match(line)
        if m:
            eps.append({"seed": int(m[2]), "success": m[3] == "True", "final_cov": float(m[4]),
                        "max_cov": float(m[5]), "len": int(m[6]), "calls": int(m[7])})
        elif line.startswith("{'ckpt'"):
            row = ast.literal_eval(line.strip())
            tag = f"{os.path.splitext(row['ckpt'])[0]}__{row['mode'].replace('=', '')}__{row['weights']}"
            path = os.path.join(out, tag + ".json")
            assert len(eps) == row["episodes"], (log, tag, len(eps))
            if not os.path.exists(path):
                json.dump({**row, "per_episode": eps}, open(path, "w"), indent=1); print("wrote", path)
            eps = []
