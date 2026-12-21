"""WXY-JEPA 训练与评估：S1 物层 -> S2 象层 -> S3 义层 -> S4 联合微调。"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import env
from .domain import Domain
from .model import revgrad, D, N_DO, WXYJEPA, do_onehot, vicreg
from .sadl import sadl_bridge

torch.set_num_threads(int(os.environ.get("WXY_THREADS", "4")))   # 多进程并行时设 WXY_THREADS=1/2，避免线程超订（实测超订会让小批量 MLP 慢 50×）

DEV = torch.device("cpu")


def T(x, **kw):
    return torch.as_tensor(x, device=DEV, **kw)

PRIOR_SCALE = 0.2   # 象层方向先验的幅度
H_SHORT = 2         # 短视界 MPC 步数
EP_LEN = 40         # 与 env.collect / env_t.collect 的默认 ep_len 一致


# ------------------------------------------------------------------ 数据
class Data:
    def __init__(self, n_episodes=300, seed=0):
        d = DOM.collect(n_episodes=n_episodes, seed=seed)
        self.theta = torch.as_tensor(d.get("theta", np.zeros(len(d["s"]))))
        self.s = torch.as_tensor(d["s"])
        self.s2 = torch.as_tensor(d["s2"])
        self.a = torch.as_tensor(d["a"])
        self.do = torch.as_tensor(d["do"])
        self.contact = torch.as_tensor(d["contact"])
        self.goal = torch.as_tensor(d["goal"])
        self.n = self.s.shape[0]
        # 目标状态：推动者保持在原位，方块在目标处
        self.s_goal = torch.cat([self.s[:, 0:2], self.goal], -1)
        # INTACT 的 A(a_{t-1})：上一拍的 do 符号；episode 首拍没有前驱 -> <none>（索引 N_DO）。
        # collect 按 episode 顺序展开、每段 EP_LEN 拍，所以 i % EP_LEN == 0 就是首拍。
        do_np = d["do"].astype(np.int64)
        prev = np.full(self.n, N_DO, dtype=np.int64)
        prev[1:] = do_np[:-1]
        prev[np.arange(self.n) % EP_LEN == 0] = N_DO
        self.prev_do = torch.as_tensor(prev)

    def batch(self, bs, rng):
        idx = torch.as_tensor(rng.integers(0, self.n, bs))
        th = self.theta[idx].numpy()
        # 目标只通过 goal_feat（向量）注入，绝不画进观测：否则 goal 信息会泄进物层状态 s，
        # 模型学到的动力学变成"向圈移动"，闭环直接崩（实测 0.90 -> 0.25）。
        o, o2 = DOM.obs_of(self.s[idx].numpy(), th), DOM.obs_of(self.s2[idx].numpy(), th)
        og = DOM.obs_of(self.s_goal[idx].numpy(), th)
        return dict(o=o.to(DEV), o2=o2.to(DEV), og=og.to(DEV),
                    a=self.a[idx].to(DEV), do=self.do[idx].to(DEV),
                    prev=self.prev_do[idx].to(DEV),
                    contact=self.contact[idx].to(DEV), s=self.s[idx].to(DEV),
                    s2=self.s2[idx].to(DEV), goal=self.goal[idx].to(DEV),
                    s_goal=self.s_goal[idx].to(DEV))

    def roll_batch(self, bs, rng, K=4, C=4):
        """Roll-JEPA 窗口：起点 t0 的观测 o、t0+K 的未来观测 o_fut、动作块 a[t0:t0+C]、
        下一段 a[t0+K:t0+K+C]，以及双端的义条件 goal_feat。窗口不跨 episode。"""
        L = K + C                                         # 需要动作偏移 0..L-1；观测只需要 0 与 K
        lead = np.arange(self.n) % EP_LEN
        valid = np.where(lead <= EP_LEN - L)[0]
        i0 = rng.choice(valid, bs, replace=True)
        th = self.theta[i0].numpy()
        o = DOM.obs_of(self.s[i0].numpy(), th).to(DEV)
        o_fut = DOM.obs_of(self.s[i0 + K].numpy(), th).to(DEV)
        A = torch.stack([self.a[i0 + j] for j in range(L)], 1)       # (bs, L, 2)
        s0 = self.s[i0].to(DEV); sF = self.s[i0 + K].to(DEV)
        g0 = self.goal[i0].to(DEV); gF = self.goal[i0 + K].to(DEV)
        gf = torch.cat([g0, s0[:, 2:4] - g0], -1)
        gf_fut = torch.cat([gF, sF[:, 2:4] - gF], -1)
        return dict(o=o, o_fut=o_fut, a_chunk=A[:, :C].to(DEV),
                    a_chunk_next=A[:, K:K + C].to(DEV), gf=gf, gf_fut=gf_fut)


# ------------------------------------------------------------------ 阶段
def _xcorr(x, y):
    """标准化互协方差（平方均值）：两组的线性相关强度，越小越解耦。"""
    x = x - x.mean(0, keepdim=True); y = y - y.mean(0, keepdim=True)
    x = x / (x.std(0, keepdim=True) + 1e-6); y = y / (y.std(0, keepdim=True) + 1e-6)
    return ((x.t() @ y) / x.shape[0]).pow(2).mean()


def intent_losses(m, b, s_t, s_t1=None, local_detach=False):
    """INTACT 意图头 G_η 的两路似然（local / goal 共享同一 actor，只换 m_t）。

    m_local = s_{t+1} − s_t   （s_{t+1} 走在线编码器，保留梯度：动作监督反向塑造编码器）
    m_goal  = sg(s_g) − s_t   （s_g 走 EMA 目标编码器并 detach：stop-gradient 锚）
    动作字母表是 33 个 do 符号 => 官方 masked Gaussian NLL 的离散类比 = CE。
    """
    if s_t1 is None:
        s_t1 = m.enc(b["o2"])
    s_g = m.enc_t(b["og"]).detach()
    # local_detach：local 分支只训意图头 G_η，不反写编码器的象几何（理论 §5.2 义不伤象）
    logits_loc = m.intent(s_t, (s_t1.detach() if local_detach else s_t1) - s_t, b["prev"])
    logits_goal = m.intent(s_t, s_g - s_t, b["prev"])
    l_loc = F.cross_entropy(logits_loc, b["do"])
    l_goal = F.cross_entropy(logits_goal, b["do"])
    return l_loc, l_goal, logits_loc, logits_goal


def roll_losses(m, data, rng, bs=64, K=4, C=4, w_feat=0.0, w_policy=0.0, stop_grad=False):
    """Roll-JEPA 式辅助损失（只返回加权后的标量损失与统计量）。

    - 时间分解：z_hat = roll(s_t, a_t..a_{t+K-1})，仅终点与 enc(o_{t+K}) 算 MSE（BPTT 贯穿）；
    - 双端动作头：同一 policy 在 s_t 与 s_{t+K} 各预测一段 C 步动作块，L1（动作除以 U_MAX 归一）；
    - 两端均走在线 enc（无 EMA target / 无 stop-gradient），与 Roll-JEPA 一致。
    """
    rb = data.roll_batch(bs, rng, K, C)
    if stop_grad:
        # --roll_sg：只让 roll/policy 学，不把梯度回传给编码器。
        # 用来隔离"表征被 roll 损失旋转"这一副作用（v1.4 的 ρ_euclid 翻负就是这个症状）。
        with torch.no_grad():
            s0 = m.enc(rb["o"]); sF = m.enc(rb["o_fut"])
        s0 = s0.detach(); sF = sF.detach()
    else:
        s0 = m.enc(rb["o"]); sF = m.enc(rb["o_fut"])
    loss = torch.zeros((), device=DEV)
    stats = {}
    if getattr(m, "roll", None) is not None and w_feat > 0:
        z_hat = m.roll(s0, rb["a_chunk"])
        l_feat = F.mse_loss(z_hat, sF)
        loss = loss + w_feat * l_feat
        stats["feat"] = l_feat
    if getattr(m, "policy", None) is not None and w_policy > 0:
        p0 = m.policy(s0, rb["gf"]); pF = m.policy(sF, rb["gf_fut"])
        scale = 1.0 / DOM.U_MAX
        l_cur = F.l1_loss(p0, rb["a_chunk"] * scale)
        l_next = F.l1_loss(pF, rb["a_chunk_next"] * scale)
        loss = loss + w_policy * (l_cur + 1.0 * l_next)
        stats["act_cur"] = l_cur; stats["act_next"] = l_next
    return loss, stats


def stage1(m, data, rng, steps=400, bs=64, lr=1e-3, log=50, factor=0.0,
           intent_local=0.0, intent_goal=0.0, sadl=0.0,
           roll_w=0.0, roll_policy_w=0.0, roll_k=4, roll_chunk=4, roll_noreg=False,
           roll_sg=False, local_detach=False):
    has_intent = getattr(m, "intent", None) is not None
    has_roll = getattr(m, "roll", None) is not None
    params = (list(m.enc.parameters()) + list(m.pred.parameters())
              + list(m.dec.parameters()) + list(m.readout.parameters())
              + list(m.factor.parameters()))
    if has_intent:
        params += list(m.intent.parameters())
    if has_roll:
        params += list(m.roll.parameters()) + list(m.policy.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    hist = []
    for it in range(steps):
        b = data.batch(bs, rng)
        s, h_feat = m.enc.forward_with_feat(b["o"])     # s = Z（物层潜状态），h_feat = H（投影前隐特征，SADL 用）
        m.meaning.update_stats(s)                       # 象层白化统计（metric=white 时义尺度用）
        # Roll-JEPA 的 --roll_noreg：预测目标改走在线编码器（不 detach、无 EMA），并关掉 VICReg
        s_t = m.enc(b["o2"]) if roll_noreg else m.enc_t(b["o2"])
        p = m.pred(s, b["a"])
        l_pred = F.mse_loss(p, s_t.detach() if not roll_noreg else s_t)
        l_rec = F.mse_loss(m.dec(s), b["o"])
        l_rd = F.mse_loss(m.readout(s), b["s"])
        l_v = vicreg(s)
        loss = l_pred + 0.3 * l_rec + 1.0 * l_rd + (0.0 if roll_noreg else 0.5) * l_v
        if factor > 0:
            # F1：前半只编码 p_a、后半只编码 p_b。
            # own 探针保证"该读的读得出"，交叉项用标准化互协方差（线性 CCA 惩罚）压"不该读的"。
            # 相比 GRL 梯度反转，协方差惩罚是有界的二次型，不会把表征整体摧毁。
            a_h, b_h = m.factor.split(s)
            pa_h, pb_h = m.factor.own(s)
            l_fact = (F.mse_loss(pa_h, b["s"][:, :2]) + F.mse_loss(pb_h, b["s"][:, 2:4])
                      + _xcorr(a_h, b["s"][:, 2:4]) + _xcorr(b_h, b["s"][:, :2]))
            loss = loss + factor * l_fact
        msg = ""
        if has_intent and (intent_local > 0 or intent_goal > 0):
            l_il, l_ig, _, _ = intent_losses(m, b, s, local_detach=local_detach)
            loss = loss + intent_local * l_il + intent_goal * l_ig
            msg += f" intent_loc={l_il.item():.3f} intent_goal={l_ig.item():.3f}"
        if sadl > 0:
            sb = sadl_bridge(h_feat, s, demand_fn=vicreg)
            loss = loss + sadl * sb["loss"]
            msg += (f" SADL={sb['loss'].item():.4f} kSD={sb['kappa_SD'].item():+.3f}"
                    f" (k={sb['k'].item():.3f} q={sb['q'].item():.3f})")
        if has_roll and (roll_w > 0 or roll_policy_w > 0):
            l_r, st = roll_losses(m, data, rng, bs, roll_k, roll_chunk, roll_w, roll_policy_w,
                                  stop_grad=roll_sg)
            loss = loss + l_r
            if "feat" in st:
                msg += f" roll_feat={st['feat'].item():.4f}"
            if "act_cur" in st:
                msg += f" roll_act={st['act_cur'].item():.3f}/{st['act_next'].item():.3f}"
        opt.zero_grad(); loss.backward(); opt.step()
        m.ema_update(0.995)
        hist.append([l_pred.item(), l_rec.item(), l_rd.item(), l_v.item()])
        if log and (it + 1) % log == 0:
            print(f"  S1 {it+1:4d}/{steps} pred={l_pred.item():.4f} rec={l_rec.item():.4f} "
                  f"read={l_rd.item():.4f} vic={l_v.item():.4f}{msg}")
    return np.array(hist)


def stage2(m, data, rng, steps=300, bs=64, lr=1e-3, log=50, contact=0.0):
    for p in list(m.enc.parameters()) + list(m.pred.parameters()):
        p.requires_grad_(False)
    opt = torch.optim.Adam(list(m.fsq.parameters()) + list(m.sigma.parameters())
                           + list(m.lift.parameters()) + list(m.idm.parameters())
                           + list(m.edge.parameters())
                           + list(m.contact_head.parameters()), lr=lr)
    hist = []
    for it in range(steps):
        b = data.batch(bs, rng)
        with torch.no_grad():
            s = m.enc(b["o"]); s2 = m.enc_t(b["o2"])
            p = m.pred(s, b["a"])
        z, _ = m.fsq(s)
        z2 = m.fsq.quantize(s2)
        zp = m.fsq.quantize(p)
        d1h = do_onehot(b["do"])
        l_tr = F.mse_loss(m.sigma(z, d1h), z2)                 # 象层转移
        l_cm = F.mse_loss(m.sigma(z, d1h), zp)                 # 对易子 κ3 的直接监督
        l_lift = F.mse_loss(m.lift(z), s)
        # 关键：提升必须与 L0 预测器一致——规划时用的是 lift(Σ(z,do))，
        # 所以直接优化"象层推演经提升后 ≈ 物层预测"，而不是只对齐码空间。
        l_lift_dyn = F.mse_loss(m.lift(m.sigma(z, d1h)), p)
        l_rt = F.mse_loss(m.dec(m.lift(z)), b["o"])            # 往返一致（直接优化 κ1）
        l_idm = F.cross_entropy(m.idm(z, z2), b["do"])
        # 坏标签修正：几何间隙判据在粘着推动下恒为 0，改用"方块是否被真正推动"
        pushed = ((b["s2"][:, 2:4] - b["s"][:, 2:4]).norm(dim=1) > 1e-6).float()
        l_edge = F.binary_cross_entropy_with_logits(m.edge(z), pushed)
        # F2：象层接触节点——从"这一步之后"的潜预测读是否会推动
        l_ct = F.binary_cross_entropy_with_logits(m.contact_head(p), pushed)
        loss = (l_tr + l_cm + l_lift + 1.0 * l_lift_dyn + 0.5 * l_rt + 0.3 * l_idm
                + 0.2 * l_edge + contact * l_ct)
        opt.zero_grad(); loss.backward(); opt.step()
        hist.append([l_tr.item(), l_cm.item(), l_lift.item(), l_idm.item(), l_edge.item()])
        if log and (it + 1) % log == 0:
            print(f"  S2 {it+1:4d}/{steps} trans={l_tr.item():.4f} comm={l_cm.item():.4f} "
                  f"lift={l_lift.item():.4f} rt={l_rt.item():.4f} "
                  f"idm={l_idm.item():.3f} edge={l_edge.item():.3f}")
    return np.array(hist)


def stage3(m, data, rng, steps=300, bs=64, lr=1e-3, log=50, sparse=0.0, leak=0.0, subspace=0.0):
    """义层：把"任务代价"当目标来学度量（κ4 从指标变成训练目标）。"""
    for p in m.meaning.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam(m.meaning.parameters(), lr=lr)
    hist = []
    for it in range(steps):
        b = data.batch(bs, rng)
        with torch.no_grad():
            s = m.enc(b["o"]); s2 = m.enc_t(b["o2"])
            s_g = m.enc_t(b["og"])
            p = m.pred(s, b["a"])
            z = m.fsq.quantize(s)
        m.meaning.update_stats(s)
        gf = m.goal_feat(b["s"], b["goal"])
        alpha = m.meaning.alpha(s, gf)
        R = m.meaning.readout(s, alpha)
        if subspace > 0:
            # 结构性去泄漏：充分性只要求读回"目标真正约束的量"（方块 p_b），
            # 推动者 p_a 走反探针——义坐标保留它的能力被梯度反转压制。
            l_suff = F.mse_loss(m.meaning.suff(R)[:, 2:4], b["s"][:, 2:4])
            l_adv = F.mse_loss(m.meaning.adv(revgrad(R, 1.0)), b["s"][:, :2])
        else:
            l_suff = F.mse_loss(m.meaning.suff(R), b["s"])             # 任务充分性探针（旧：读回全部 4 维）
            l_adv = torch.zeros((), device=DEV)
        # 度量对齐：d_g 的排序必须与任务代价（方块到目标的距离）一致
        d_g = m.meaning.dist(s, s_g, alpha)
        d_task = torch.norm(b["s"][:, 2:4] - b["goal"], dim=1)
        d_gn = d_g / (d_g.mean().detach() + 1e-6)
        d_tn = d_task / (d_task.mean().detach() + 1e-6)
        l_metric = (d_gn - d_tn).abs().mean()
        # 义尺度下的符象一致性
        l_com = (m.meaning.dist(p, m.lift(z), alpha)
                 - m.meaning.dist(s2, m.lift(m.fsq.quantize(s2)), alpha)) ** 2
        # 义坍缩约束：度量必须保留最小有效秩（否则排序退化、规划等代价）
        h = m.meaning.spectrum_entropy(alpha).mean()
        l_ent = F.relu(0.60 - h) ** 2 + sparse * h
        # 泄漏正则：原子权重只应落在"影响任务代价"的方向上。
        # 任务方向 = ∂‖p_b − goal‖/∂s（经物理读出回传），义原子与它的余弦平方越大越该被重视。
        l_leak = torch.zeros((), device=DEV)
        if leak > 0:
            s_ = s.detach().requires_grad_(True)
            c_task = torch.norm(m.readout(s_)[:, 2:4] - b["goal"], dim=1).sum()
            g_task, = torch.autograd.grad(c_task, s_)
            gh = g_task / (g_task.norm(dim=1, keepdim=True) + 1e-8)
            proj = (gh @ m.meaning.atoms()) ** 2                 # (B,K) ∈ [0,1]
            l_leak = (m.meaning.eigenvalues(alpha) * (1 - proj)).sum(-1).mean()
        loss = (l_metric + 0.8 * l_suff + 0.1 * l_com.mean() + 2.0 * l_ent
                + leak * l_leak + subspace * l_adv)
        opt.zero_grad(); loss.backward(); opt.step()
        hist.append([l_metric.item(), l_suff.item(), l_com.mean().item()])
        if log and (it + 1) % log == 0:
            print(f"  S3 {it+1:4d}/{steps} metric={l_metric.item():.4f} suff={l_suff.item():.4f} "
                  f"com={l_com.mean().item():.4f}")
    return np.array(hist)


def stage4(m, data, rng, steps=150, bs=64, lr=2e-4, log=50,
           intent_local=0.0, intent_goal=0.0, sadl=0.0,
           roll_w=0.0, roll_policy_w=0.0, roll_k=4, roll_chunk=4, roll_noreg=False,
           roll_sg=False, local_detach=False):
    """联合微调：度量回灌到物层预测损失。"""
    has_intent = getattr(m, "intent", None) is not None
    has_roll = getattr(m, "roll", None) is not None
    for p in m.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for it in range(steps):
        b = data.batch(bs, rng)
        s, h_feat = m.enc.forward_with_feat(b["o"])
        m.meaning.update_stats(s)
        s_t = m.enc(b["o2"]) if roll_noreg else m.enc_t(b["o2"])
        p = m.pred(s, b["a"])
        gf = m.goal_feat(b["s"], b["goal"])
        alpha = m.meaning.alpha(s, gf)
        l_pred = (m.meaning.dist(p, s_t if roll_noreg else s_t.detach(), alpha) ** 2).mean()
        l_v = vicreg(s)
        l_rd = F.mse_loss(m.readout(s), b["s"])
        loss = l_pred + (0.0 if roll_noreg else 0.5) * l_v + 0.3 * l_rd
        if has_intent and (intent_local > 0 or intent_goal > 0):
            l_il, l_ig, _, _ = intent_losses(m, b, s, local_detach=local_detach)
            loss = loss + intent_local * l_il + intent_goal * l_ig
        if sadl > 0:
            sb = sadl_bridge(h_feat, s, demand_fn=vicreg)
            loss = loss + sadl * sb["loss"]
        if has_roll and (roll_w > 0 or roll_policy_w > 0):
            l_r, _ = roll_losses(m, data, rng, bs, roll_k, roll_chunk, roll_w, roll_policy_w,
                                 stop_grad=roll_sg)
            loss = loss + l_r
        opt.zero_grad(); loss.backward(); opt.step()
        m.ema_update()
    for p in m.enc.parameters():
        p.requires_grad_(True)


# ------------------------------------------------------------------ 指标
def _spearman(x, y):
    x = np.asarray(x); y = np.asarray(y)
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean(); ry -= ry.mean()
    den = np.linalg.norm(rx) * np.linalg.norm(ry) + 1e-8
    return float((rx @ ry) / den)


@torch.no_grad()
def evaluate(m, data, rng, n=512):
    b = data.batch(n, rng)
    s, h_feat = m.enc.forward_with_feat(b["o"]); s2 = m.enc_t(b["o2"])
    p = m.pred(s, b["a"])
    z = m.fsq.quantize(s)
    z2 = m.fsq.quantize(s2)
    zp = m.fsq.quantize(p)
    s_rec = m.lift(z)
    o_rec = m.dec(s_rec)
    gf = m.goal_feat(b["s"], b["goal"])
    alpha = m.meaning.alpha(s, gf)

    den = torch.norm(b["o"].flatten(1), dim=1) + 1e-8
    k1 = (torch.norm((o_rec - b["o"]).flatten(1), dim=1) / den).mean().item()
    o_raw = m.dec(s)
    k1_raw = (torch.norm((o_raw - b["o"]).flatten(1), dim=1) / den).mean().item()
    R = m.meaning.readout(s, alpha)
    R2 = m.meaning.readout(s_rec, alpha)
    k2 = (torch.norm(R - R2, dim=1) / (torch.norm(R, dim=1) + 1e-8)).mean().item()
    k3 = (torch.norm(m.sigma(z, do_onehot(b["do"])) - zp, dim=1)
          / (torch.norm(z, dim=1) + 1e-8)).mean().item()
    s_g = m.enc_t(b["og"])
    d_pred = m.meaning.dist(p, s_g, alpha)
    d_true = m.meaning.dist(s2, s_g, alpha)
    k4 = ((d_pred - d_true).abs() / (d_true.abs() + 1e-6)).mean().item()
    rho = _spearman(d_pred.cpu().numpy(), d_true.cpu().numpy())
    ent = m.meaning.spectrum_entropy(alpha).mean().item()
    # 象层守恒补测：谱熵只测分布，测不出幅度塌缩与整体旋转（理论 §2.1 命题 1 注）
    z_norm = float(s.norm(dim=1).mean())
    z_std = float(s.std(dim=0).mean())
    z_mean_norm = float(s.mean(0).norm())

    kk = [min(max(x, 0.0), 1.0) for x in (k1, k2, k3, k4)]
    K = float(np.exp(-(0.2 * kk[0] + 0.2 * kk[1] + 0.3 * kk[2] + 0.3 * kk[3])))
    out = dict(kappa1=k1, kappa1_raw=k1_raw, kappa2=k2, kappa3=k3, kappa4=k4,
               spearman=rho, K=K, spec_entropy=ent,
               z_norm=z_norm, z_std=z_std, z_mean_norm=z_mean_norm)

    # ---- INTACT 意图头指标（如果模型带 G_η）----
    if getattr(m, "intent", None) is not None:
        s1 = m.enc(b["o2"])                        # 在线编码器（local 端带梯度方向）
        l_loc = m.intent(s, s1 - s, b["prev"])
        l_goal = m.intent(s, s_g - s, b["prev"])
        acc_loc = (l_loc.argmax(-1) == b["do"]).float().mean().item()
        acc_goal = (l_goal.argmax(-1) == b["do"]).float().mean().item()
        pg = torch.softmax(l_goal, -1)
        ent_goal = (-(pg * (pg + 1e-8).log()).sum(-1)).mean().item() / np.log(N_DO)
        out.update(intent_local_acc=acc_loc, intent_goal_acc=acc_goal,
                   intent_goal_entropy=ent_goal,
                   intent_local_loss=float(F.cross_entropy(l_loc, b["do"])),
                   intent_goal_loss=float(F.cross_entropy(l_goal, b["do"])))

    # ---- SADL 供需诊断（E1：不训练也要能读）----
    sb = sadl_bridge(h_feat, s, demand_fn=vicreg)
    out["sadl"] = dict(
        h_cef=float(sb["h_cef"]), z_cef=float(sb["z_cef"]),
        d_over_d0=float(sb["d_over_d0"]), q_reg=float(sb["q_reg"]), q_exc=float(sb["q_exc"]),
        q=float(sb["q"]), k=float(sb["k"]), k_exc=float(sb["k_exc"]), k_tr=float(sb["k_tr"]),
        kappa_SD=float(sb["kappa_SD"]), bridge_loss=float(sb["loss"]))

    # ---- Roll-JEPA 组件诊断（如果模型带 roll/policy）----
    if getattr(m, "roll", None) is not None:
        rrng = np.random.default_rng(777)                 # 独立 RNG：不扰动主评估流
        K = m.roll.k
        C = m.policy.chunk if getattr(m, "policy", None) is not None else 4
        rb = data.roll_batch(256, rrng, K, C)
        s0 = m.enc(rb["o"]); sF = m.enc(rb["o_fut"])
        z_hat = m.roll(s0, rb["a_chunk"])
        den = torch.norm(sF, dim=1) + 1e-8
        out["roll"] = dict(k=K, chunk=C,
                           feat_rel_err=float((torch.norm(z_hat - sF, dim=1) / den).mean()),
                           persist_rel_err=float((torch.norm(s0 - sF, dim=1) / den).mean()))
        if getattr(m, "policy", None) is not None:
            p0 = m.policy(s0, rb["gf"])
            scale = 1.0 / DOM.U_MAX
            A_tab = torch.as_tensor(np.stack([DOM.do_to_action(i) for i in range(N_DO)]),
                                    dtype=torch.float32, device=DEV)
            pred_act = (p0[:, 0] * DOM.U_MAX).clamp(-DOM.U_MAX, DOM.U_MAX)
            true_do = torch.cdist(rb["a_chunk"][:, 0], A_tab).argmin(1)
            out["roll"].update(
                policy_chunk_l1=float(F.l1_loss(p0, rb["a_chunk"] * scale)),
                policy_first_l1=float(F.l1_loss(p0[:, 0], rb["a_chunk"][:, 0] * scale)),
                policy_first_do_acc=float((torch.cdist(pred_act, A_tab).argmin(1) == true_do)
                                          .float().mean()))
    return out


# ------------------------------------------------------------------ 规划
@torch.no_grad()
def _cem(m, s0, target, alpha, mode="wxy", goal_xy=None,
         horizon=2, pop=32, iters=4, elite=8, mu0=None, dyn="pred"):
    """潜空间 CEM。mode: wxy=义尺度 d_g / euclid=潜欧氏 / oracle=读出层物理距离 / roll_*=Roll-JEPA 度量

    mu0 是象层给出的方向先验（do 符号 → 动作），作为优化的初值。
    dyn=roll 时用 Roll-JEPA 时间分解循环预测器的共享 step MLP 替代 m.pred。
    """
    mu = torch.zeros(horizon, 2, device=DEV) if mu0 is None else mu0.repeat(horizon, 1).clone()
    sig = torch.full((horizon, 2), 0.03, device=DEV)
    sig_floor = 0.01
    s0 = s0.view(1, D)
    step_fn = m.roll.step if dyn == "roll" else m.pred
    for _ in range(iters):
        U = (mu + sig * torch.randn(pop, horizon, 2, device=DEV)).clamp(-DOM.U_MAX, DOM.U_MAX)
        st = s0.expand(pop, D).clone()
        for h in range(horizon):
            st = step_fn(st, U[:, h])
        if mode == "wxy":
            cost = m.meaning.dist(st, target.expand_as(st), alpha.expand(pop, -1))
        elif mode == "oracle":
            y = m.readout(st)[:, 2:4]
            gxy = T(goal_xy, dtype=torch.float32).view(1, 2)
            cost = torch.norm(y - gxy, dim=1)
        else:
            cost = torch.norm(st - target, dim=1)
        idx = cost.argsort()[:elite]
        mu = U[idx].mean(0)
        sig = (U[idx].std(0) + sig_floor).clamp(max=0.05)
    return mu[0]


@torch.no_grad()
def symbolic_search(m, s, s_g, alpha, depth=4, beam=6):
    """象层纯符号搜索（束搜索）。

    在 33 个 do 符号构成的动作字母表上做深度 depth 的束搜索，
    全部在离散码空间用 Σ 推演，代价用义尺度 d_g 对**真目标**评估。
    返回首步 do 符号与预测的累计代价。
    """
    z0 = m.fsq.quantize(s)
    all_do = do_onehot(torch.arange(N_DO, dtype=torch.long, device=DEV))
    cur = [(z0, 0)]                       # (z, 首步符号)
    best = (1e9, 0)
    for d in range(depth):
        Z = torch.cat([c[0] for c in cur], 0).repeat_interleave(N_DO, 0)
        D = all_do.repeat(len(cur), 1)
        nz = m.sigma(Z, D)
        c = m.meaning.dist(m.lift(nz), s_g.expand(Z.shape[0], -1),
                           alpha.expand(Z.shape[0], -1))
        if d == 0:
            firsts = torch.arange(N_DO, dtype=torch.long, device=DEV)
        else:
            firsts = torch.cat([torch.full((N_DO,), c0, dtype=torch.long, device=DEV) for _, c0 in cur])
        k = min(beam, c.numel())
        vals, idx = c.topk(k, largest=False)
        cur = [(nz[i].unsqueeze(0), int(firsts[i])) for i in idx]
        if float(vals[0]) < best[0]:
            best = (float(vals[0]), int(firsts[idx[0]]))
    return best[1], best[0]


@torch.no_grad()
def plan_episode(m, init_state, goal, mode="wxy", th=0.0):
    st = init_state.copy()
    goal32 = T(goal, dtype=torch.float32)
    acts = []
    prev = torch.full((1,), N_DO, dtype=torch.long, device=DEV)   # INTACT: t=0 用 <none> 历史槽
    sym = 0
    pending = []                                                   # Roll policy 开环动作块队列（numpy 2D 动作）
    for _ in range(40):
        if pending:
            au = pending.pop(0)
            acts.append(au)
            st = DOM.step_state(st, au)
            if np.linalg.norm(st[2:4] - goal) < DOM.GOAL_TOL:
                return True, len(acts)
            continue
        s = m.enc(DOM.obs_of(st, th).to(DEV))
        s_g = m.enc_t(DOM.obs_of(np.concatenate([st[0:2], goal]), th, goal).to(DEV))
        gf = m.goal_feat(T(st, dtype=torch.float32).view(1, 4),
                         goal32.view(1, 2))
        alpha = m.meaning.alpha(s, gf)
        if mode in ("roll_policy", "roll_policy_exec"):
            # Roll-JEPA 解耦部署：预测器整体移除，动作头只看 (s_t, goal_feat) -> 动作块。
            #   roll_policy      = 每步只看首动作后重规划（滚动时域）
            #   roll_policy_exec = 执行整段动作块再重规划（对应官方 action_execution_horizon）
            chunk = (m.policy(s, gf)[0] * DOM.U_MAX).clamp(-DOM.U_MAX, DOM.U_MAX)
            chunk_np = chunk.cpu().numpy().astype(np.float64)
            if mode == "roll_policy_exec":
                pending = [c for c in chunk_np[1:]]
            au = chunk_np[0]
            acts.append(au)
            st = DOM.step_state(st, au)
            if np.linalg.norm(st[2:4] - goal) < DOM.GOAL_TOL:
                return True, len(acts)
            continue
        if mode == "guarded_roll":
            # 三件套合流：INTACT 给候选池（G_η top-8）→ Roll-JEPA 的 K 步循环预测器推演终点
            # → 义尺度 d_g 复核。区别于 guarded（单步 m.pred + 单步代价）。
            logits = m.intent(s, s_g - s, prev)
            top = logits[0].topk(8).indices
            A = T(np.stack([DOM.do_to_action(int(i)) for i in top]), dtype=torch.float32)
            rep = A.unsqueeze(1).repeat(1, m.roll.k, 1)          # 同方向重复 K 步（保持不动点）
            p = m.roll(s.expand(8, -1), rep)
            c = m.meaning.dist(p, s_g.expand(8, -1), alpha.expand(8, -1))
            sym = int(top[int(c.argmin())])
            u = T(DOM.do_to_action(sym), dtype=torch.float32)
            prev = torch.full((1,), sym, dtype=torch.long, device=DEV)
        elif mode in ("direct", "guarded") or mode.startswith(("guardedk", "guardedh", "guardedb")):
            # INTACT 的部署模式（离散 do 字母表版）：
            #   direct     = 取 G_η 条件众数，零搜索，一步一个 do 符号；
            #   guarded    = 在 direct 的 top-8 候选里再用义尺度代价验证（官方 Guarded-A 的局部 CEM）；
            #   guardedk<K>= 候选池大小扫描（K=2/4/8/16/33；33 = 纯 d_g 全搜，等价 greedy_wxy）；
            #   guardedh<H>= 用 H 步 m.pred 推演的终点义尺度复核（多步版 guarded）。
            logits = m.intent(s, s_g - s, prev)
            if mode == "direct":
                sym = int(logits.argmax(-1)[0])
            else:
                if mode.startswith("guardedk"):
                    k = int(mode[len("guardedk"):])
                elif mode.startswith("guardedh"):
                    k = 8
                else:
                    k = 8
                top = logits[0].topk(k).indices
                A = T(np.stack([DOM.do_to_action(int(i)) for i in top]), dtype=torch.float32)
                if mode.startswith("guardedh"):
                    H = int(mode[len("guardedh"):])
                    p = s.expand(k, -1)
                    for _ in range(H):
                        p = m.pred(p, A)
                else:
                    p = m.pred(s.expand(k, -1), A)
                c = m.meaning.dist(p, s_g.expand(k, -1), alpha.expand(k, -1))
                if mode.startswith("guardedb"):
                    # 一步与两步代价的凸组合（w 取 mode 末位 /10）：用两步"朝向"纠一步的近视
                    w2 = int(mode[len("guardedb"):]) / 10.0
                    p2 = m.pred(p, A)
                    c2 = m.meaning.dist(p2, s_g.expand(k, -1), alpha.expand(k, -1))
                    c = (1 - w2) * c + w2 * c2
                sym = int(top[int(c.argmin())])
            u = T(DOM.do_to_action(sym), dtype=torch.float32)
            prev = torch.full((1,), sym, dtype=torch.long, device=DEV)
        elif mode in ("wxy", "symbolic"):
            sym, _ = symbolic_search(m, s, s_g, alpha)
            act = T(DOM.do_to_action(sym), dtype=torch.float32)
            if mode == "symbolic":
                u = act                                 # 纯象层：直接用符号给出的动作
            else:                                       # 象层给初值，物层 CEM 精修
                u = _cem(m, s, s_g, alpha, "wxy", goal,
                         horizon=H_SHORT, mu0=act * PRIOR_SCALE)
        elif mode == "euclid_h3":
            u = _cem(m, s, s_g, alpha, "euclid", goal, horizon=H_SHORT)
        elif mode == "euclid_h8":   # 长视界平面 CEM：V-JEPA2 风格的搜索代价增长
            u = _cem(m, s, s_g, alpha, "euclid", goal, horizon=8, pop=24, iters=3)
        elif mode.startswith("roll_"):
            # Roll-JEPA 时间分解预测器做 CEM：roll_wxy_h4 / roll_euclid_h8 / roll_oracle_h4 ...
            _, metric, hs = mode.split("_")
            u = _cem(m, s, s_g, alpha, metric, goal, horizon=int(hs[1:]), dyn="roll")
        else:                        # oracle：用物理读出层给出的正确度量（上界参考）
            u = _cem(m, s, s_g, alpha, "oracle", goal, horizon=H_SHORT)
        au = u.cpu().numpy().astype(np.float64)
        acts.append(au)
        st = DOM.step_state(st, au)
        if np.linalg.norm(st[2:4] - goal) < DOM.GOAL_TOL:
            return True, len(acts)
    return False, len(acts)


@torch.no_grad()
def ranking_eval(m, data, rng, n_states=150, n_act=64, modes=("wxy", "euclid", "oracle")):
    """一步动作排序测试（模型质量，不含控制器累积误差）。

    给定状态，采样 n_act 个候选动作；用真值仿真算出每个动作后"方块到目标"的距离，
    再看三种代价能否把动作排对：Spearman、top-1 遗憾、top-1 命中率。
    """
    res = {k: dict(sp=[], regret=[], hit=[]) for k in modes}
    # 白化统计（用模型 buffer；若尚未初始化则从 data 现场拟合）
    wn = getattr(m.meaning, "z_stats_n", None)
    if ("euclid_white" in modes or m.meaning.metric == "white") and (wn is None or wn.item() == 0):
        # 白化统计缺失（例如旧 ckpt 或从磁盘加载后）：用当前编码器在 1024 个观测上现场拟合
        b0 = data.batch(1024, rng)
        with torch.no_grad():
            m.meaning.update_stats(m.enc(b0["o"]), momentum=0.0)
    for _ in range(n_states):
        st, goal, th = DOM.random_start(rng)
        s = m.enc(DOM.obs_of(st, th).to(DEV))
        s_g = m.enc_t(DOM.obs_of(np.concatenate([st[0:2], goal]), th, goal).to(DEV))
        al = m.meaning.alpha(s, m.goal_feat(T(st, dtype=torch.float32).view(1, 4),
                                           T(goal, dtype=torch.float32).view(1, 2)))
        A = T(rng.uniform(-DOM.U_MAX, DOM.U_MAX, (n_act, 2)), dtype=torch.float32)
        p = m.pred(s.expand(n_act, -1), A)
        true_d = np.array([np.linalg.norm(DOM.step_state(st, a.cpu().numpy().astype(np.float64))[2:4] - goal)
                           for a in A])
        d0 = float(np.linalg.norm(st[2:4] - goal))
        span = float(true_d.max() - true_d.min()) + 1e-8
        for mode in modes:
            if mode == "wxy":
                c = m.meaning.dist(p, s_g.expand_as(p), al.expand(n_act, -1))
            elif mode == "euclid_white":
                c = m.meaning.dist_euclid_white(p, s_g.expand_as(p))
            elif mode == "oracle":
                g = T(goal, dtype=torch.float32).view(1, 2)
                c = torch.norm(m.readout(p)[:, 2:4] - g, dim=1)
            else:
                c = torch.norm(p - s_g, dim=1)
            c = c.cpu().numpy()
            i = int(c.argmin())
            res[mode]["sp"].append(_spearman(-c, -true_d))
            res[mode]["regret"].append(float(true_d[i] - true_d.min()) / span)
            res[mode]["hit"].append(float(true_d[i] < d0))
    out = {}
    for mode in modes:
        out[mode] = dict(spearman=float(np.mean(res[mode]["sp"])),
                         regret=float(np.mean(res[mode]["regret"])),
                         hit=float(np.mean(res[mode]["hit"])))
        print(f"  排序[{mode:7s}] rho={out[mode]['spearman']:.3f} "
              f"regret={out[mode]['regret']:.3f} top1命中={out[mode]['hit']:.3f}")
    return out


def plan_greedy(m, init_state, goal, cost="wxy", th=0.0):
    """纯贪心：每步在 33 个 do 符号上直接取代价最小者，不经 CEM。

    把"度量质量"与"控制器"分开——闭环里只剩度量本身在决策。
    """
    st = init_state.copy()
    goal32 = T(goal, dtype=torch.float32)
    A33 = T(np.stack([DOM.do_to_action(i) for i in range(N_DO)]), dtype=torch.float32)
    for k in range(1, 41):
        s = m.enc(DOM.obs_of(st, th).to(DEV))
        s_g = m.enc_t(DOM.obs_of(np.concatenate([st[0:2], goal]), th, goal).to(DEV))
        gf = m.goal_feat(T(st, dtype=torch.float32).view(1, 4), goal32.view(1, 2))
        alpha = m.meaning.alpha(s, gf)
        p = m.pred(s.expand(N_DO, -1), A33)
        if cost == "wxy":
            c = m.meaning.dist(p, s_g.expand(N_DO, -1), alpha.expand(N_DO, -1))
        elif cost == "oracle":
            g = goal32.view(1, 2)
            c = torch.norm(m.readout(p)[:, 2:4] - g, dim=1)
        else:
            c = torch.norm(p - s_g, dim=1)
        if getattr(m, "use_contact_cost", False) and cost != "oracle":
            cn = c / (c.mean().detach() + 1e-6)
            keep = torch.sigmoid(m.contact_head(p))          # 该动作后是否仍能推动方块
            c = cn + getattr(m, 'contact_w', 0.5) * (1.0 - keep)
        st = DOM.step_state(st, A33[int(c.argmin())].cpu().numpy().astype(np.float64))
        if np.linalg.norm(st[2:4] - goal) < DOM.GOAL_TOL:
            return True, k
    return False, 40


def plan_eval(m, n_ep=60, seed=123, modes=("wxy", "symbolic", "euclid_h3", "euclid_h8", "oracle")):
    rng = np.random.default_rng(seed)
    starts = [DOM.random_start(rng) for _ in range(n_ep)]   # (state, goal, theta)
    out = {}
    for mode in modes:
        succ, steps = 0, []
        for st, gl, th in starts:
            if mode.startswith("greedy_"):
                ok, k = plan_greedy(m, st, gl, mode.split("_", 1)[1], th)
            else:
                ok, k = plan_episode(m, st, gl, mode, th)
            succ += int(ok); steps.append(k)
        out[mode] = dict(success=succ / n_ep, mean_steps=float(np.mean(steps)))
        print(f"  规划[{mode}] 成功率={out[mode]['success']:.2f} 平均步数={out[mode]['mean_steps']:.1f}")
    return out


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--s1", type=int, default=400)
    ap.add_argument("--s2", type=int, default=300)
    ap.add_argument("--s3", type=int, default=300)
    ap.add_argument("--s4", type=int, default=150)
    ap.add_argument("--clip", type=int, default=1, help="1=启用义坍缩约束")
    ap.add_argument("--sparse", type=float, default=0.0, help="义的稀疏化压力（诱发义坍缩）")
    ap.add_argument("--leak", type=float, default=0.0, help="无关维度泄漏正则权重")
    ap.add_argument("--subspace", type=float, default=0.0, help="结构性去泄漏（目标子空间 + 反探针）开关")
    ap.add_argument("--factor", type=float, default=0.0, help="F1 物层因子化权重（双探针 + 交叉探针 GRL）")
    ap.add_argument("--contact", type=float, default=0.0, help="F2 接触节点：>0 开启训练，并在规划代价中加接触项")
    ap.add_argument("--intent_local", type=float, default=0.0,
                    help="INTACT 意图头 G_η 的 local 似然权重（官方 0.1；>0 才建头并训练）")
    ap.add_argument("--intent_goal", type=float, default=0.0,
                    help="INTACT 意图头 G_η 的 goal 似然权重（官方 0.05）")
    ap.add_argument("--sadl", type=float, default=0.0,
                    help="SADL 供需正则 λ_S（官方 0.01；0=关）")
    ap.add_argument("--roll_w", type=float, default=0.0,
                    help="Roll-JEPA 时间分解循环预测器：终点未来特征 MSE 权重（0=关）")
    ap.add_argument("--roll_policy_w", type=float, default=0.0,
                    help="Roll-JEPA 双端共享动作块头：L1 权重（0=关）")
    ap.add_argument("--roll_k", type=int, default=4, help="时间分解步数 K（Roll 官方 4）")
    ap.add_argument("--roll_chunk", type=int, default=4, help="动作块长度 C（每步 1 个 2D 动作）")
    ap.add_argument("--metric", choices=["learned", "white"], default="learned",
                    help="义尺度坐标系：learned=原始潜空间（默认）；white=白化规范坐标（旋转/缩放不变）")
    ap.add_argument("--intent_local_detach", action="store_true",
                    help="local 意图分支对 encoder stop-gradient（义不伤象）")
    ap.add_argument("--roll_sg", action="store_true",
                    help="roll 损失对编码器 stop-gradient（只训 roll/policy，不旋转表征）")
    ap.add_argument("--roll_noreg", action="store_true",
                    help="Roll-JEPA 式去防坍缩：预测目标走在线编码器（不 detach）+ 关 VICReg")
    ap.add_argument("--env", type=str, default="push", choices=["push", "pusht"],
                    help="push=32x32x2 简化域；pusht=96x96x3 T 形视觉域")
    ap.add_argument("--device", type=str, default="cpu", choices=["cpu", "mps"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="results/run.json")
    ap.add_argument("--ablate-only", action="store_true")
    args = ap.parse_args()

    os.makedirs("results", exist_ok=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    global DOM, DEV
    DOM = Domain(args.env)
    if args.device == "mps":
        if not torch.backends.mps.is_available():
            raise SystemExit("MPS 不可用")
        DEV = torch.device("mps")
        print(f"[device] mps | model={torch.backends.mps.is_built()} | torch={torch.__version__}")
    else:
        DEV = torch.device("cpu")
    t0 = time.time()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    print(f"[data] 采集 {args.episodes} 条 episode ...")
    data = Data(args.episodes, seed=args.seed)
    print(f"[data] 转移数 = {data.n}")

    with_roll = bool(args.roll_w > 0 or args.roll_policy_w > 0)
    m = WXYJEPA(clip_metric=bool(args.clip), cin=DOM.cin, obs=DOM.obs,
                with_intent=bool(args.intent_local > 0 or args.intent_goal > 0),
                with_roll=with_roll, roll_k=args.roll_k, roll_chunk=args.roll_chunk,
                metric=args.metric)
    m.use_contact_cost = bool(args.contact > 0)
    if args.ablate_only:
        m.load_state_dict(torch.load("results/model.pt", map_location="cpu"), strict=False)
    m = m.to(DEV)

    print("[S1] 物层自监督")
    h1 = stage1(m, data, rng, steps=args.s1, factor=args.factor,
                intent_local=args.intent_local, intent_goal=args.intent_goal, sadl=args.sadl,
                roll_w=args.roll_w, roll_policy_w=args.roll_policy_w,
                roll_k=args.roll_k, roll_chunk=args.roll_chunk, roll_noreg=args.roll_noreg,
                roll_sg=args.roll_sg, local_detach=args.intent_local_detach)
    print("[S2] 象层接地")
    h2 = stage2(m, data, rng, steps=args.s2, contact=args.contact)
    print("[S3] 义层对齐")
    h3 = stage3(m, data, rng, steps=args.s3, sparse=args.sparse, leak=args.leak,
                subspace=args.subspace)
    if args.s4 > 0:
        print("[S4] 联合微调（度量回灌）")
        stage4(m, data, rng, steps=args.s4,
               intent_local=args.intent_local, intent_goal=args.intent_goal, sadl=args.sadl,
               roll_w=args.roll_w, roll_policy_w=args.roll_policy_w,
               roll_k=args.roll_k, roll_chunk=args.roll_chunk, roll_noreg=args.roll_noreg,
               roll_sg=args.roll_sg, local_detach=args.intent_local_detach)

    res = dict(args=vars(args))
    res["kappa"] = evaluate(m, data, rng)
    print("[metrics]", json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                   for k, v in res["kappa"].items()}))
    res["ranking"] = ranking_eval(m, data, rng, modes=("wxy", "euclid", "euclid_white", "oracle"))
    modes = ("wxy", "symbolic", "euclid_h3", "euclid_h8", "oracle")
    if getattr(m, "intent", None) is not None:
        modes = modes + ("direct", "guarded")
    if with_roll:
        modes = modes + ("roll_wxy_h4", "roll_wxy_h8", "roll_euclid_h4", "roll_euclid_h8",
                         "roll_policy", "roll_policy_exec")
        if getattr(m, "intent", None) is not None:
            modes = modes + ("guarded_roll",)
    res["plan"] = plan_eval(m, modes=modes)
    res["greedy"] = plan_eval(m, n_ep=60, modes=("greedy_wxy", "greedy_euclid", "greedy_oracle"))
    res["curve"] = dict(s1=h1.tolist(), s2=h2.tolist(), s3=h3.tolist())
    res["elapsed_s"] = time.time() - t0

    tag = os.path.basename(args.out).replace("run_", "").replace(".json", "")
    torch.save({k: v.detach().cpu() for k, v in m.state_dict().items()},
               f"results/model_{tag}.pt")
    print(f"[ckpt] results/model_{tag}.pt")
    with open(args.out, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"[done] {time.time()-t0:.1f}s -> {args.out}")


if __name__ == "__main__":
    import os
    os.makedirs("results", exist_ok=True)
    main()
