"""义尺度的盲区：按初始横向错位分桶，看两类度量的成功率差。"""
import json, os, sys
import numpy as np, torch
from wxyjepa import env, train
torch.set_num_threads(4)
ckpt = sys.argv[1] if len(sys.argv) > 1 else ("results/model_main.pt" if os.path.exists("results/model_main.pt") else "results/model.pt")
m = train.WXYJEPA(); m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False); m.eval()
rng = np.random.default_rng(777)
rows = []
for _ in range(240):
    st, goal = env.random_start(rng)
    d = goal - st[2:4]; d = d / (np.linalg.norm(d) + 1e-8)
    perp = np.array([-d[1], d[0]])
    lat = abs(float((st[:2] - st[2:4]) @ perp))          # 横向错位
    res = {c: train.plan_greedy(m, st, goal, c)[0] for c in ["wxy", "euclid"]}
    rows.append((lat, int(res["wxy"]), int(res["euclid"])))
lat = np.array([r[0] for r in rows])
edges = [0, 0.02, 0.04, 0.07, 1.0]
print(f"{'横向错位区间':>14} {'n':>4} {'义尺度':>7} {'欧氏':>7} {'差':>7}")
out = []
for a, b in zip(edges[:-1], edges[1:]):
    msk = (lat >= a) & (lat < b)
    if msk.sum() < 8:
        continue
    w = np.mean([r[1] for r, k in zip(rows, msk) if k])
    e = np.mean([r[2] for r, k in zip(rows, msk) if k])
    print(f"{a:.2f}–{b:.2f}     {msk.sum():4d} {w:7.2f} {e:7.2f} {w-e:+7.2f}")
    out.append(dict(lo=a, hi=b, n=int(msk.sum()), wxy=float(w), euclid=float(e)))
json.dump(out, open("results/blind_spot.json", "w"), indent=2)
