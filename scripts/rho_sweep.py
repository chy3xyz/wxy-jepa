"""各向异性上界 ρ 的权衡扫描：排序精度 vs 相干偏置 vs 闭环成功率。"""
import json, os, sys
import numpy as np, torch
from wxyjepa import env, train
from wxyjepa.model import N_DO
torch.set_num_threads(4)
ckpt = sys.argv[1] if len(sys.argv) > 1 else ("results/model_main.pt" if os.path.exists("results/model_main.pt") else "results/model.pt")
m = train.WXYJEPA(); m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False); m.eval()
rB = np.random.default_rng(9); rG = np.random.default_rng(321)
Sb = [env.random_start(rB) for _ in range(100)]
Sg = [env.random_start(rG) for _ in range(48)]
A = np.stack([env.do_to_action(i) for i in range(N_DO)])
ang = np.arctan2(A[:, 1], A[:, 0])
rows = []
for rho in [32, 8, 4, 2, 1]:
    m.meaning.rho = float(rho)
    rhos, bias, ent = [], [], []
    for st, goal in Sb:
        s = m.enc(env.render(st)); s_g = m.enc_t(env.render(np.concatenate([st[0:2], goal])))
        al = m.meaning.alpha(s, m.goal_feat(torch.as_tensor(st, dtype=torch.float32).view(1, 4),
                                            torch.as_tensor(goal, dtype=torch.float32).view(1, 2)))
        with torch.no_grad():
            p = m.pred(s.expand(N_DO, -1), torch.as_tensor(A, dtype=torch.float32))
            c = m.meaning.dist(p, s_g.expand(N_DO, -1), al.expand(N_DO, -1)).numpy()
            ent.append(m.meaning.spectrum_entropy(al).mean().item())
        true = np.array([np.linalg.norm(env.step_state(st, A[i])[2:4] - goal) for i in range(N_DO)])
        rhos.append(train._spearman(-c, -true))
        i0 = int(true.argmin())
        bias.append((ang[c.argmin()] - ang[i0] + np.pi) % (2 * np.pi) - np.pi)
    bias = np.degrees(np.array(bias))
    ok = sum(int(train.plan_greedy(m, st, gl, "wxy")[0]) for st, gl in Sg)
    rows.append(dict(rho=rho, entropy=float(np.mean(ent)), ranking_rho=float(np.mean(rhos)),
                     bias_deg=float(bias.mean()), bias_ratio=float(abs(bias.mean()) / max(bias.std(), 1e-6)),
                     bias_std_deg=float(bias.std()), greedy_success=ok / len(Sg)))
    print(rows[-1])
json.dump(rows, open("results/rho_sweep.json", "w"), indent=2)
