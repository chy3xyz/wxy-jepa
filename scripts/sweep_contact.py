"""F2 权重扫描（复用 kappa_coh.rollout，保证与 κ5 表同源）。"""
import json, sys
import numpy as np, torch
from wxyjepa import env
from wxyjepa.model import WXYJEPA
sys.path.insert(0, ".")
from scripts.kappa_coh import rollout, stats

torch.set_num_threads(4)
m = WXYJEPA(); m.load_state_dict(torch.load("results/model_f2.pt"), strict=False); m.eval()
rng = np.random.default_rng(5150)
starts = [env.random_start(rng) for _ in range(120)]
out = {}
for w in [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]:
    m.contact_w = w
    rows = [(lambda r: stats(r[1], r[2], r[0]))(rollout(m, st, gl, "wxy")) for st, gl in starts]
    out[w] = dict(success=float(np.mean([r["ok"] for r in rows])),
                  contact=float(np.mean([r["contact_ratio"] for r in rows])))
    print(f"  w={w:4.1f}  成功率={out[w]['success']:.3f}  接触维持率={out[w]['contact']:.3f}")
json.dump(out, open("results/contact_sweep.json", "w"), indent=2)
print("saved")
