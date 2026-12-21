"""扫描：象层先验强度 × 视界，看闭环成功率。"""
import os, sys, numpy as np, torch
from wxyjepa import env, train
torch.set_num_threads(4)
ckpt = sys.argv[1] if len(sys.argv) > 1 else ("results/model_main.pt" if os.path.exists("results/model_main.pt") else "results/model.pt")
m = train.WXYJEPA(); m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False); m.eval()
rng = np.random.default_rng(321); starts = [env.random_start(rng) for _ in range(40)]
def run(mode):
    ok = 0
    for st, gl in starts:
        s, _ = train.plan_episode(m, st, gl, mode); ok += int(s)
    return ok / len(starts)
print("baselines:", {k: round(run(k), 2) for k in ["symbolic", "euclid_h3", "oracle"]})
for pri in [0.0, 0.5, 1.0]:
    for h in [2, 3]:
        train.PRIOR_SCALE = pri; train.H_SHORT = h
        print(f"prior={pri:.1f} H={h}  wxy={run('wxy'):.2f}")
