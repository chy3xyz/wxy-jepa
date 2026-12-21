"""潜几何诊断：把"潜欧氏距离"的构成拆成 任务信号 / 干扰项。

核心量（外观干扰比）：
    Ξ = 干扰位移引起的平均潜距离 / 同幅度任务位移引起的平均潜距离

干扰项取两类：
  · p_a（推动者位置）：目标只约束方块，推动者位置是任务无关自由度 —— 两个域都有
  · θ（方块朝向）：每回合随机、不参与评分、不改变物理 —— 只有视觉域有

输出还包含"信号曲线" S(δ)，用来看潜度量是否与真实位移成比例（度量保真度）。
"""
import json
import sys

import numpy as np
import torch

from wxyjepa import env, train
from wxyjepa.domain import Domain
from wxyjepa.env import N_DIR
from wxyjepa.model import WXYJEPA

sys.path.insert(0, ".")
import scripts.verify_t as V
from scripts.verify_t import rollout as rollout_t, IDX_DWELL  # 复用同一份闭环实现

torch.set_num_threads(4)

DELTAS = [0.02, 0.04, 0.07, 0.15]
REF = 0.07
NDIR = 8
ANGLES = np.linspace(0, 2 * np.pi, NDIR, endpoint=False)
DIRS = np.stack([np.cos(ANGLES), np.sin(ANGLES)], axis=1)


def unit_square_shift(st, idx, d, u):
    out = st.copy()
    out[idx:idx + 2] = st[idx:idx + 2] + d * u
    return out


@torch.no_grad()
def measure(name, ckpt, n=100, seed=1):
    dom = Domain(name)
    train.DOM = dom
    m = WXYJEPA(cin=dom.cin, obs=dom.obs)
    m.load_state_dict(torch.load(ckpt), strict=False)
    m.eval()

    def E(st, th):
        return m.enc(dom.obs_of(st, th))

    rng = np.random.default_rng(seed)
    sig = {d: [] for d in DELTAS}
    nui_a = []
    nui_th = []
    norm_s = []
    sig_g = []          # 义度量下的任务信号（同一参考位移）
    nui_a_g = []        # 义度量下的 p_a 干扰
    sg = {d: [] for d in DELTAS}

    for _ in range(n):
        out = dom.random_start(rng)
        st, goal, th = out[0], out[1], out[2]
        s0 = E(st, th)
        norm_s.append(float(torch.norm(s0)))
        gf = m.goal_feat(torch.as_tensor(st, dtype=torch.float32).view(1, 4),
                         torch.as_tensor(goal, dtype=torch.float32).view(1, 2))
        al = m.meaning.alpha(s0, gf)

        def dg(s1):
            return float(m.meaning.dist(s0, s1, al))   # 义尺度（同一 alpha）

        for d in DELTAS:
            for u in DIRS:
                s1 = E(unit_square_shift(st, 2, d, u), th)
                sig[d].append(float(torch.norm(s1 - s0)))
                sg[d].append(dg(s1))
        for u in DIRS:
            s2 = E(unit_square_shift(st, 0, REF, u), th)
            nui_a.append(float(torch.norm(s2 - s0)))
            nui_a_g.append(dg(s2))
        if name == "pusht":
            for dang in (np.pi / 6, np.pi / 2, np.pi):
                nui_th.append([float(torch.norm(E(st, th + dang) - s0)), dang])

    sig_m = {d: float(np.mean(v)) for d, v in sig.items()}
    # 度量保真度：S(δ)/δ 应随 δ 变化尽可能小（越小越线性）
    slope = {d: sig_m[d] / d for d in DELTAS}
    lin = float(max(slope.values()) / min(slope.values()))

    res = dict(domain=name, ckpt=ckpt,
               latent_norm=float(np.mean(norm_s)),
               signal={str(k): v for k, v in sig_m.items()},
               slope_per_unit={str(k): v for k, v in slope.items()},
               signal_linearity_dev=lin,
               nuisance_pa=float(np.mean(nui_a)),
               Xi_pa=float(np.mean(nui_a) / sig_m[REF]),
               Xi_pa_per_unit=float((np.mean(nui_a) / REF) / slope[REF]),
               # 义度量下的同一对比：若 Ξ 降下来，说明义尺度做的就是"压干扰方向"
               signal_wxy={str(d): float(np.mean(v)) for d, v in sg.items()},
               Xi_pa_wxy=float(np.mean(nui_a_g) / np.mean(sg[REF])))

    if nui_th:
        th_arr = np.array([x[0] for x in nui_th])
        ang = np.array([x[1] for x in nui_th])
        res["nuisance_theta"] = {f"{int(np.degrees(a))}deg": float(th_arr[ang == a].mean()) for a in (np.pi / 6, np.pi / 2, np.pi)}
        res["Xi_theta_90"] = float(th_arr[ang == np.pi / 2].mean() / sig_m[REF])
    return res, m, dom


def dwell_rate(m, dom, cost, n=40, seed=7):
    """闭环里选择"驻留"动作的比例 —— 解释"方块 78% 的步数没被推动"。"""
    V.DOM = dom
    rng = np.random.default_rng(seed)
    rec, oks = [], []
    for _ in range(n):
        st, goal, th = dom.random_start(rng)
        ok, k, _, _ = rollout_t(m, st, goal, th, cost, record=rec)
        oks.append(int(ok))
    rec = np.array(rec)
    # 动作序号 = dir*len(AMPS)+amp（见 env.DO_SYMBOLS），驻留单列
    big = (rec % len(env.AMPS) == 1) & (rec != IDX_DWELL)
    small = (rec % len(env.AMPS) == 0) & (rec != IDX_DWELL)
    mag = np.array([np.linalg.norm(env.do_to_action(int(i))) for i in rec])
    return dict(success=float(np.mean(oks)),
                dwell=float((rec == IDX_DWELL).mean()),
                frac_big=float(big.mean()),
                frac_small=float(small.mean()),
                mean_step=float(mag.mean()),
                steps=len(rec))


def main():
    ck_push = sys.argv[1] if len(sys.argv) > 1 else "results/model_main.pt"
    ck_t = sys.argv[2] if len(sys.argv) > 2 else "results/model_pusht.pt"
    out = {}
    for name, ckpt in [("push", ck_push), ("pusht", ck_t)]:
        r, m, dom = measure(name, ckpt)
        out[name] = r
        print(f"[{name}] ‖s‖={r['latent_norm']:.2f} "
              f"S({REF})={r['signal'][str(REF)]:.3f} Ξ_pa={r['Xi_pa']:.2f} "
              f"Ξ_pa(义)={r['Xi_pa_wxy']:.2f} "
              f"线性偏差×{r['signal_linearity_dev']:.2f}", flush=True)
        print(f"   S(δ)/δ: " + "  ".join(f"{d}:{v:.2f}" for d, v in r["slope_per_unit"].items()), flush=True)
        if "Xi_theta_90" in r:
            print(f"   θ 干扰: S(90°)={r['nuisance_theta']['90deg']:.3f} Ξ_θ={r['Xi_theta_90']:.2f}", flush=True)
        if name == "pusht":
            for cost in ("wxy", "euclid", "oracle"):
                dr = dwell_rate(m, dom, cost)
                out.setdefault("dwell", {})[cost] = dr
                print(f"   [{cost}] 驻留率={dr['dwell']:.2f} 成功率={dr['success']:.2f}", flush=True)

    json.dump(out, open("results/geom.json", "w"), ensure_ascii=False, indent=2)
    print("saved -> results/geom.json")


if __name__ == "__main__":
    main()