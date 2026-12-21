"""诊断：象层（Σ）到底能不能排名动作？"""
import os, sys, numpy as np, torch
from wxyjepa import env, train
from wxyjepa.model import N_DO, do_onehot
torch.set_num_threads(4)
ckpt = sys.argv[1] if len(sys.argv) > 1 else ("results/model_main.pt" if os.path.exists("results/model_main.pt") else "results/model.pt")
m = train.WXYJEPA(); m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False); m.eval()
rng = np.random.default_rng(5)
A = torch.as_tensor(np.stack([env.do_to_action(i) for i in range(N_DO)]), dtype=torch.float32)
rows = {"sigma(1步)": [], "pred(1步)": [], "sigma(3步)": [], "euclid_sigma": []}
err1 = []
for _ in range(120):
    st, goal = env.random_start(rng)
    s = m.enc(env.render(st))
    s_g = m.enc_t(env.render(np.concatenate([st[0:2], goal])))
    al = m.meaning.alpha(s, m.goal_feat(torch.as_tensor(st, dtype=torch.float32).view(1, 4),
                                        torch.as_tensor(goal, dtype=torch.float32).view(1, 2)))
    z = m.fsq.quantize(s)
    with torch.no_grad():
        z1 = m.sigma(z.expand(N_DO, -1), do_onehot(torch.arange(N_DO)))
        p1 = m.pred(s.expand(N_DO, -1), A)
        z3 = z1
        for _k in range(2):
            z3 = m.sigma(z3, do_onehot(torch.arange(N_DO)))
        c_sig = m.meaning.dist(m.lift(z1), s_g.expand(N_DO, -1), al.expand(N_DO, -1)).numpy()
        c_prd = m.meaning.dist(p1, s_g.expand(N_DO, -1), al.expand(N_DO, -1)).numpy()
        c_s3 = m.meaning.dist(m.lift(z3), s_g.expand(N_DO, -1), al.expand(N_DO, -1)).numpy()
        c_eu = torch.norm(m.lift(z1) - s_g, dim=1).numpy()
        # Σ 一步的真实误差
        err1.append(float(torch.norm(m.lift(z1) - p1.detach(), dim=1).mean()))
    true = np.array([np.linalg.norm(env.step_state(st, A[i].numpy().astype(np.float64))[2:4]-goal)
                     for i in range(N_DO)])
    for k, c in [("sigma(1步)", c_sig), ("pred(1步)", c_prd), ("sigma(3步)", c_s3), ("euclid_sigma", c_eu)]:
        rows[k].append(train._spearman(-c, -true))
    i = int(c_sig.argmin())
    rows.setdefault("hit", []).append(float(true[i] <= true.min() + 0.005))
for k, v in rows.items():
    print(f"{k:14s} rho={np.mean(v):+.3f}")
print("Σ vs pred 的潜差 :", round(float(np.mean(err1)), 4))
# 真·最优动作 vs 全字母表最优的量化误差
gaps = []
for _ in range(200):
    st, goal = env.random_start(rng)
    best = min(np.linalg.norm(env.step_state(st, A[i].numpy().astype(np.float64))[2:4]-goal)
               for i in range(N_DO))
    fine = min(np.linalg.norm(env.step_state(st, np.array([0.08*np.cos(t), 0.08*np.sin(t)]))[2:4]-goal)
               for t in np.linspace(0, 2*np.pi, 72, endpoint=False))
    gaps.append(best - fine)
print("字母表量化损失（相对 72 方向）:", round(float(np.mean(gaps)), 5))
