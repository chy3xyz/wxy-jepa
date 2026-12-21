"""闭环为何反转：度量的系统性偏置 vs 随机误差。"""
import os, sys, numpy as np, torch
from wxyjepa import env, train
from wxyjepa.model import N_DO
torch.set_num_threads(4)
ckpt = sys.argv[1] if len(sys.argv) > 1 else ("results/model_main.pt" if os.path.exists("results/model_main.pt") else "results/model.pt")
m = train.WXYJEPA(); m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False); m.eval()
rng = np.random.default_rng(9)
A = np.stack([env.do_to_action(i) for i in range(N_DO)])
angles = np.arctan2(A[:, 1], A[:, 0])
out = {}
for _ in range(150):
    st, goal = env.random_start(rng)
    s = m.enc(env.render(st)); s_g = m.enc_t(env.render(np.concatenate([st[0:2], goal])))
    al = m.meaning.alpha(s, m.goal_feat(torch.as_tensor(st, dtype=torch.float32).view(1, 4),
                                        torch.as_tensor(goal, dtype=torch.float32).view(1, 2)))
    with torch.no_grad():
        p = m.pred(s.expand(N_DO, -1), torch.as_tensor(A, dtype=torch.float32))
        c_w = m.meaning.dist(p, s_g.expand(N_DO, -1), al.expand(N_DO, -1)).numpy()
        c_e = torch.norm(p - s_g, dim=1).numpy()
    true = np.array([np.linalg.norm(env.step_state(st, A[i])[2:4] - goal) for i in range(N_DO)])
    star = A[true.argmin()]; astar = np.arctan2(star[1], star[0])
    for k, c in [("wxy", c_w), ("euclid", c_e)]:
        a = angles[c.argmin()]
        d = (a - astar + np.pi) % (2 * np.pi) - np.pi
        out.setdefault(k, []).append(d)
for k, v in out.items():
    v = np.degrees(np.array(v))
    print(f"{k:7s} 有符号角误差: 均值={v.mean():+6.1f}°  std={v.std():5.1f}°  |均值|/std={abs(v.mean())/max(v.std(),1e-6):.2f}")
