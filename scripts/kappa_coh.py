"""C：把「闭环为什么差」变成可测指标 —— κ_coh（误差相干度）与 κ5（接触维持）。

用法：PYTHONPATH=. python3 scripts/kappa_coh.py results/model_main.pt results/model_sub.pt
"""
import json
import sys

import numpy as np
import torch

from wxyjepa import env, train
from wxyjepa.model import N_DO, WXYJEPA

torch.set_num_threads(4)
A33 = torch.as_tensor(np.stack([env.do_to_action(i) for i in range(N_DO)]), dtype=torch.float32)
IDX_DWELL = N_DO - 1


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


@torch.no_grad()
def rollout(m, init_state, goal, cost):
    """贪心跑一局，记录每步的有符号方向误差、接触状态、是否成功。"""
    st = init_state.copy()
    goal32 = torch.as_tensor(goal, dtype=torch.float32)
    deltas, conts, n_act = [], [], 0
    for k in range(1, 41):
        s = m.enc(env.render(st))
        s_g = m.enc_t(env.render(np.concatenate([st[0:2], goal])))
        gf = m.goal_feat(torch.as_tensor(st, dtype=torch.float32).view(1, 4), goal32.view(1, 2))
        alpha = m.meaning.alpha(s, gf)
        p = m.pred(s.expand(N_DO, -1), A33)
        if cost == "wxy":
            c = m.meaning.dist(p, s_g.expand(N_DO, -1), alpha.expand(N_DO, -1))
        elif cost == "oracle":
            c = torch.norm(m.readout(p)[:, 2:4] - goal32.view(1, 2), dim=1)
        else:
            c = torch.norm(p - s_g, dim=1)
        w_ct = getattr(m, "contact_w", 0.0)
        if w_ct > 0 and cost != "oracle":
            c = c / (c.mean() + 1e-6) + w_ct * (1.0 - torch.sigmoid(m.contact_head(p)))
        i = int(c.argmin())
        # 理想方向：该状态下用真实物理走一步、方块离目标最近的那个符号（与 diag_bias 同口径）
        if i != IDX_DWELL:
            true = np.array([np.linalg.norm(env.step_state(st, env.do_to_action(j))[2:4] - goal)
                             for j in range(N_DO)])
            a = env.do_to_action(i); sa = env.do_to_action(int(true.argmin()))
            th, th_star = np.arctan2(a[1], a[0]), np.arctan2(sa[1], sa[0])
            deltas.append(wrap(th - th_star))
            n_act += 1
        st_prev = st.copy()
        st = env.step_state(st, A33[i].numpy().astype(np.float64))
        # 有效接触：方块是否被真正推动（gap 判据受 0.12 边界影响恒为假，不可用）
        conts.append(float(np.linalg.norm(st[2:4] - st_prev[2:4]) > 1e-9))
        if np.linalg.norm(st[2:4] - goal) < env.GOAL_TOL:
            return True, deltas, conts
    return False, deltas, conts


def stats(deltas, conts, ok):
    d = np.asarray(deltas) if deltas else np.zeros(1)
    mean = float(np.degrees(d.mean()))
    rms = float(np.degrees(np.sqrt((d ** 2).mean())))
    coh = abs(mean) / (rms + 1e-9)
    # 最长连续断触
    best = cur = 0
    for c in conts:
        cur = 0 if c else cur + 1
        best = max(best, cur)
    return dict(bias_deg=mean, rms_deg=rms, kappa_coh=coh,
                contact_ratio=float(np.mean(conts)) if conts else 0.0,
                longest_break=best, ok=int(ok))


def run(path, n_ep=120, seed=5150):
    m = WXYJEPA()
    m.load_state_dict(torch.load(path), strict=False)
    m.eval()
    m.use_contact_cost = "f2" in path      # F2：规划代价里加接触维持项
    rng = np.random.default_rng(seed)
    starts = [env.random_start(rng) for _ in range(n_ep)]
    out = {}
    for cost in ["wxy", "euclid", "oracle"]:
        rows = [(lambda r: stats(r[1], r[2], r[0]))(rollout(m, st, gl, cost)) for st, gl in starts]
        agg = {k: float(np.mean([r[k] for r in rows])) for k in
               ["bias_deg", "rms_deg", "kappa_coh", "contact_ratio", "longest_break", "ok"]}
        agg["success"] = agg.pop("ok")
        out[cost] = agg
        print(f"  [{cost:6s}] 成功率={agg['success']:.3f} 偏置={agg['bias_deg']:+.1f}° "
              f"RMS={agg['rms_deg']:.1f}° κ_coh={agg['kappa_coh']:.2f} "
              f"接触率={agg['contact_ratio']:.2f} 最长断触={agg['longest_break']:.1f}步")
    return out


if __name__ == "__main__":
    paths = sys.argv[1:] or ["results/model_main.pt"]
    allout = {}
    for p in paths:
        print(f"[{p}]")
        allout[p.split('_')[-1].replace('.pt', '')] = run(p)
    json.dump(allout, open("results/kappa_coh.json", "w"), ensure_ascii=False, indent=2)
    print("saved -> results/kappa_coh.json")