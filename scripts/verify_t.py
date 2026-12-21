"""视觉域复验：300 局贪心 + κ5 接触维持 + 有符号偏置（口径与 kappa_coh 一致）。"""
import json

import numpy as np
import torch

from wxyjepa import env, train
from wxyjepa.domain import Domain
from wxyjepa.model import N_DO, WXYJEPA

torch.set_num_threads(4)
DOM = Domain("pusht")
train.DOM = DOM
A33 = torch.as_tensor(np.stack([env.do_to_action(i) for i in range(N_DO)]), dtype=torch.float32)
IDX_DWELL = N_DO - 1


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


@torch.no_grad()
def rollout(m, st, goal, th, cost, H=40, record=None):
    """record: 若传入 list，则逐步追加所选动作序号（供诊断复用，不另写实现）。"""
    st = st.copy()
    deltas, conts = [], []
    g32 = torch.as_tensor(goal, dtype=torch.float32).view(1, 2)
    for k in range(1, H + 1):
        s = m.enc(DOM.obs_of(st, th))
        s_g = m.enc_t(DOM.obs_of(np.concatenate([st[0:2], goal]), th))
        gf = m.goal_feat(torch.as_tensor(st, dtype=torch.float32).view(1, 4), g32)
        al = m.meaning.alpha(s, gf)
        p = m.pred(s.expand(N_DO, -1), A33)
        if cost == "wxy":
            c = m.meaning.dist(p, s_g.expand(N_DO, -1), al.expand(N_DO, -1))
        elif cost == "oracle":
            c = torch.norm(m.readout(p)[:, 2:4] - g32, dim=1)
        else:
            c = torch.norm(p - s_g, dim=1)
        i = int(c.argmin())
        if record is not None:
            record.append(i)
        if i != IDX_DWELL:
            true = np.array([np.linalg.norm(DOM.step_state(st, env.do_to_action(j))[2:4] - goal)
                             for j in range(N_DO)])
            a, sa = env.do_to_action(i), env.do_to_action(int(true.argmin()))
            deltas.append(wrap(np.arctan2(a[1], a[0]) - np.arctan2(sa[1], sa[0])))
        prev = st.copy()
        st = DOM.step_state(st, A33[i].numpy().astype(np.float64))
        conts.append(float(np.linalg.norm(st[2:4] - prev[2:4]) > 1e-9))
        if np.linalg.norm(st[2:4] - goal) < DOM.GOAL_TOL:
            return True, k, deltas, conts
    return False, H, deltas, conts


def main():
    m = WXYJEPA(cin=DOM.cin, obs=DOM.obs)
    m.load_state_dict(torch.load("results/model_pusht.pt"), strict=False)
    m.eval()

    out = {}
    for cost in ["wxy", "euclid", "oracle"]:
        oks, steps, D, Cc = [], [], [], []
        for seed in [11, 22, 33]:
            rng = np.random.default_rng(seed)
            batch = []
            for _ in range(100):
                st, goal, th = DOM.random_start(rng)
                r, k, d, c = rollout(m, st, goal, th, cost)
                batch.append(int(r)); steps.append(k); D += d; Cc += c
            oks += batch
            print(f"  [{cost:6s}] seed={seed} 100 局成功率={np.mean(batch):.2f}", flush=True)
        d = np.degrees(np.array(D))
        ok = np.array(oks)
        rms = float(np.sqrt((d ** 2).mean()))
        out[cost] = dict(success=float(ok.mean()),
                         se=float(np.sqrt(ok.mean() * (1 - ok.mean()) / len(ok))),
                         mean_steps=float(np.mean(steps)),
                         bias_deg=float(d.mean()), rms_deg=rms,
                         kappa_coh=float(abs(d.mean()) / (rms + 1e-9)),
                         contact=float(np.mean(Cc)))
        print(f"[{cost}] 成功率={out[cost]['success']:.3f}±{out[cost]['se']:.3f} "
              f"步数={out[cost]['mean_steps']:.1f} 偏置={out[cost]['bias_deg']:+.1f}° "
              f"κ_coh={out[cost]['kappa_coh']:.2f} κ5={1-out[cost]['contact']:.2f}", flush=True)

    json.dump(out, open("results/verify_pusht.json", "w"), ensure_ascii=False, indent=2)
    print("saved -> results/verify_pusht.json")

if __name__ == "__main__":
    main()
