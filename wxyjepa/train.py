"""WXY-JEPA 训练与评估：S1 物层 -> S2 象层 -> S3 义层 -> S4 联合微调。"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import env
from .bundle import extract_model_config, save_bundle
from .config import PlanConfig, SafetyConfig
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
        # 连续动作头的前驱动作 a_{t-1}（t=0 为零向量）
        a_np = d["a"].astype(np.float32)
        prev_a = np.zeros_like(a_np)
        prev_a[1:] = a_np[:-1]
        prev_a[np.arange(self.n) % EP_LEN == 0] = 0.0
        self.prev_a = torch.as_tensor(prev_a)

    def slice_episodes(self, ep_indices):
        """按整条 episode 切片返回独立子集（用于零泄漏 train/val 切分）。"""
        sub = object.__new__(Data)
        idx = np.concatenate([np.arange(e * EP_LEN, (e + 1) * EP_LEN) for e in ep_indices])
        t_idx = torch.as_tensor(idx, dtype=torch.long)
        sub.theta = self.theta[t_idx]
        sub.s = self.s[t_idx]
        sub.s2 = self.s2[t_idx]
        sub.a = self.a[t_idx]
        sub.do = self.do[t_idx]
        sub.contact = self.contact[t_idx]
        sub.goal = self.goal[t_idx]
        sub.n = sub.s.shape[0]
        sub.s_goal = self.s_goal[t_idx]
        sub.prev_do = self.prev_do[t_idx]
        sub.prev_a = self.prev_a[t_idx]
        return sub

    def batch(self, bs, rng):
        idx = torch.as_tensor(rng.integers(0, self.n, bs))
        th = self.theta[idx].numpy()
        # 目标只通过 goal_feat（向量）注入，绝不画进观测：否则 goal 信息会泄进物层状态 s，
        # 模型学到的动力学变成"向圈移动"，闭环直接崩（实测 0.90 -> 0.25）。
        o, o2 = DOM.obs_of(self.s[idx].numpy(), th), DOM.obs_of(self.s2[idx].numpy(), th)
        og = DOM.obs_of(self.s_goal[idx].numpy(), th)
        return dict(o=o.to(DEV), o2=o2.to(DEV), og=og.to(DEV),
                    a=self.a[idx].to(DEV), do=self.do[idx].to(DEV),
                    prev=self.prev_do[idx].to(DEV), prev_a=self.prev_a[idx].to(DEV),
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
        og = DOM.obs_of(self.s_goal[i0].numpy(), th).to(DEV)
        A = torch.stack([self.a[i0 + j] for j in range(L)], 1)       # (bs, L, 2)
        s0 = self.s[i0].to(DEV); sF = self.s[i0 + K].to(DEV)
        g0 = self.goal[i0].to(DEV); gF = self.goal[i0 + K].to(DEV)
        gf = torch.cat([g0, s0[:, 2:4] - g0], -1)
        gf_fut = torch.cat([gF, sF[:, 2:4] - gF], -1)
        return dict(o=o, o_fut=o_fut, og=og, s0=s0, sF=sF, g0=g0,
                    a_chunk=A[:, :C].to(DEV), a_roll=A[:, :K].to(DEV),
                    a_chunk_next=A[:, K:K + C].to(DEV), gf=gf, gf_fut=gf_fut)


# ------------------------------------------------------------------ 阶段
def _xcorr(x, y):
    """标准化互协方差（平方均值）：两组的线性相关强度，越小越解耦。"""
    x = x - x.mean(0, keepdim=True); y = y - y.mean(0, keepdim=True)
    x = x / (x.std(0, keepdim=True) + 1e-6); y = y / (y.std(0, keepdim=True) + 1e-6)
    return ((x.t() @ y) / x.shape[0]).pow(2).mean()


def intent_losses(m, b, s_t, s_t1=None, local_detach=False, shuffle_do=False):
    """INTACT 意图头 G_η 的两路似然（local / goal 共享同一 actor，只换 m_t）。

    m_local = s_{t+1} − s_t   （s_{t+1} 走在线编码器，保留梯度：动作监督反向塑造编码器）
    m_goal  = sg(s_g) − s_t   （s_g 走 EMA 目标编码器并 detach：stop-gradient 锚）
    动作字母表是 33 个 do 符号 => 官方 masked Gaussian NLL 的离散类比 = CE。
    shuffle_do=True：batch 内随机打乱 do 标签，验证 guarded 增益是否来自脚本专家监督。
    """
    if s_t1 is None:
        s_t1 = m.enc(b["o2"])
    s_g = m.enc_t(b["og"]).detach()
    # local_detach：local 分支只训意图头 G_η，不反写编码器的象几何（理论 §5.2 义不伤象）
    logits_loc = m.intent(s_t, (s_t1.detach() if local_detach else s_t1) - s_t, b["prev"])
    logits_goal = m.intent(s_t, s_g - s_t, b["prev"])
    target_do = b["do"][torch.randperm(b["do"].shape[0], device=b["do"].device)] if shuffle_do else b["do"]
    l_loc = F.cross_entropy(logits_loc, target_do)
    l_goal = F.cross_entropy(logits_goal, target_do)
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
           roll_sg=False, local_detach=False, shuffle_intent_do=False,
           no_priv_state=False, causal_self=False, cont_act=0.0, slow_feat=0.0):
    has_intent = getattr(m, "intent", None) is not None
    has_cont_act = getattr(m, "cont_act", None) is not None
    has_roll = getattr(m, "roll", None) is not None
    has_ens = getattr(m, "pred_ens", None) is not None
    has_act_idm = getattr(m, "act_idm", None) is not None
    params = (list(m.enc.parameters()) + list(m.pred.parameters())
              + list(m.dec.parameters()) + list(m.readout.parameters())
              + list(m.factor.parameters()))
    if has_ens:
        params += list(m.pred_ens.parameters())
    if has_act_idm:
        params += list(m.act_idm.parameters())
    if has_intent:
        params += list(m.intent.parameters())
    if has_cont_act:
        params += list(m.cont_act.parameters())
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
        s_tgt = s_t.detach() if not roll_noreg else s_t
        l_pred = F.mse_loss(p, s_tgt)
        if has_ens:
            # 额外预测器采用 80% 随机 bootstrap 掩码独立训练，制造认知不确定性分歧
            s_det = s.detach()
            t_det = s_tgt.detach()
            for p_net in m.pred_ens:
                mask = (torch.rand(bs, device=DEV) < 0.8).float()
                err = (p_net(s_det, b["a"]) - t_det).pow(2).mean(dim=1)
                l_pred = l_pred + (err * mask).sum() / mask.sum().clamp_min(1.0)
        if causal_self:
            # 纯像素前景 + 帧间差分加权重建（零真值状态监督，防止高分辨率下被 95% 空白背景淹没）
            w_pix = 1.0 + 10.0 * (b["o"] > 0.05).float() + 20.0 * (b["o2"] - b["o"]).abs()
            l_rec = ((m.dec(s) - b["o"]).pow(2) * w_pix).mean()
        else:
            l_rec = F.mse_loss(m.dec(s), b["o"])
        l_rd = torch.zeros((), device=DEV) if no_priv_state else F.mse_loss(m.readout(s), b["s"])
        l_v = vicreg(s)
        loss = l_pred + 0.3 * l_rec + (0.0 if no_priv_state else 1.0) * l_rd + (0.0 if roll_noreg else 0.5) * l_v
        if causal_self:
            # 1) 本体连续逆动力学：(s_t, s_{t+1}) -> a_t / U_MAX（只用智能体自己的动作，零特权状态）
            if has_act_idm:
                s2_on = m.enc(b["o2"])
                l_aidm = F.mse_loss(m.act_idm(torch.cat([s, s2_on], -1)), b["a"] / DOM.U_MAX)
            else:
                l_aidm = torch.zeros((), device=DEV)
            # 2) 反事实动作对比：pred(s, a) 必须显著比 pred(s, a_shuf) 更靠近 s_{t+1}，消除 pred(s,a)≈s 懒惰解
            perm = torch.randperm(bs, device=DEV)
            p_neg = m.pred(s.detach(), b["a"][perm])
            d_pos = (p - s_tgt).pow(2).mean(dim=1)
            d_neg = (p_neg - s_tgt).pow(2).mean(dim=1)
            l_cf = F.relu(d_pos - d_neg + 0.08).mean()
            loss = loss + 0.5 * l_aidm + 0.5 * l_cf
        if slow_feat > 0:
            # v2.0 慢特征 + 时间拓扑反折叠正则（零特权）：
            # 1) 相邻帧潜位移光滑（慢特征）；2) 批内随机远帧距离须显著大于相邻帧，防止编码器非线性折叠
            s2_on_sf = m.enc(b["o2"])
            d_adj = (s2_on_sf - s).norm(dim=1)
            perm_sf = torch.randperm(bs, device=DEV)
            d_far = (s[perm_sf].detach() - s).norm(dim=1)
            l_sf = 0.25 * d_adj.pow(2).mean() + F.relu(d_adj - d_far + 0.5).mean()
            loss = loss + slow_feat * l_sf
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
            l_il, l_ig, _, _ = intent_losses(m, b, s, local_detach=local_detach,
                                             shuffle_do=shuffle_intent_do)
            loss = loss + intent_local * l_il + intent_goal * l_ig
            msg += f" intent_loc={l_il.item():.3f} intent_goal={l_ig.item():.3f}"
        if has_cont_act and cont_act > 0:
            s_g_ca = m.enc_t(b["og"]).detach()
            l_ca = m.cont_act.nll(s, s_g_ca - s, b["prev_a"] / DOM.U_MAX, b["a"] / DOM.U_MAX)
            loss = loss + cont_act * l_ca
            msg += f" cont_nll={l_ca.item():.3f}"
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
        m.fsq.update_form_stats(z)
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


def stage3(m, data, rng, steps=300, bs=64, lr=1e-3, log=50, sparse=0.0, leak=0.0, subspace=0.0,
           no_priv_state=False, causal_self=False, multistep_dg=0.0, roll_k=4, roll_chunk=4):
    """义层：把"任务代价"当目标来学度量（κ4 从指标变成训练目标）。"""
    for p in m.meaning.parameters():
        p.requires_grad_(True)
    params = list(m.meaning.parameters())
    if no_priv_state:
        for p in m.goal_proj.parameters():
            p.requires_grad_(True)
        params += list(m.goal_proj.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    hist = []
    for it in range(steps):
        b = data.batch(bs, rng)
        with torch.no_grad():
            s = m.enc(b["o"]); s2 = m.enc_t(b["o2"])
            s_g = m.enc_t(b["og"])
            p = m.pred(s, b["a"])
            z = m.fsq.quantize(s)
        m.meaning.update_stats(s)
        m.fsq.update_form_stats(z)
        gf = m.goal_feat(b["s"], b["goal"], latent=s, goal_latent=s_g)
        alpha = m.meaning.alpha(s, gf)
        R = m.meaning.readout(s, alpha)
        if no_priv_state:
            # 纯观测无特权状态：关掉对真值 b["s"] 的回归，改用义坐标对纯潜目标特征的自洽充分性
            l_suff = F.mse_loss(m.meaning.suff(R), gf.detach())
            l_adv = torch.zeros((), device=DEV)
        elif subspace > 0:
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
        if causal_self:
            # 单步任务进展对齐（只用标量任务代价变化 Δd_task，不喂任何 4 维状态向量）：
            # 让预测终点 p 的义尺度变化与真实一步任务进展同向且成比例，直接打通单步排序 ρ_wxy
            d_g2 = m.meaning.dist(p, s_g, alpha)
            d_task2 = torch.norm(b["s2"][:, 2:4] - b["goal"], dim=1)
            dg_step = (d_g2 - d_g) / (d_g.mean().detach() + 1e-6)
            dt_step = (d_task2 - d_task) / (d_task.mean().detach() + 1e-6)
            l_step = (dg_step - dt_step).abs().mean()
            # 方向一致性：在动作真正引起方块逼近/远离目标的样本上约束 sign(dg_step) == sign(dt_step)
            moved = (dt_step.abs() > 0.01).float()
            l_dir = (F.softplus(-torch.sign(dt_step) * dg_step * 8.0) * moved).sum() / moved.sum().clamp_min(1.0)
            l_metric = l_metric + 2.0 * l_step + 0.5 * l_dir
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
        # v1.6 多步义尺度（--multistep_dg）：在冻结编码器与 RolloutPredictor 上，
        # 让 d_g 直接在 K 步循环推演终点 z_hat_K 上对齐真实 K 步任务代价与多步进展，不旋转编码器
        l_ms = torch.zeros((), device=DEV)
        if multistep_dg > 0 and getattr(m, "roll", None) is not None:
            rb = data.roll_batch(bs, rng, K=roll_k, C=roll_chunk)
            with torch.no_grad():
                rs0 = m.enc(rb["o"])
                rsg = m.enc_t(rb["og"])
                rzK = m.roll(rs0, rb["a_roll"])
            rgf = m.goal_feat(rb["s0"], rb["g0"], latent=rs0, goal_latent=rsg)
            if no_priv_state:
                rgf = rgf.detach()
            ral = m.meaning.alpha(rs0, rgf)
            rd0 = m.meaning.dist(rs0, rsg, ral)
            rdK = m.meaning.dist(rzK, rsg, ral)
            rt0 = torch.norm(rb["s0"][:, 2:4] - rb["g0"], dim=1)
            rtK = torch.norm(rb["sF"][:, 2:4] - rb["g0"], dim=1)
            rdKn = rdK / (rdK.mean().detach() + 1e-6)
            rtKn = rtK / (rtK.mean().detach() + 1e-6)
            l_ms_abs = (rdKn - rtKn).abs().mean()
            dg_K = (rdK - rd0) / (rd0.mean().detach() + 1e-6)
            dt_K = (rtK - rt0) / (rt0.mean().detach() + 1e-6)
            l_ms_step = (dg_K - dt_K).abs().mean()
            moved_K = (dt_K.abs() > 0.02).float()
            l_ms_dir = (F.softplus(-torch.sign(dt_K) * dg_K * 6.0) * moved_K).sum() / moved_K.sum().clamp_min(1.0)
            l_ms = l_ms_abs + 1.5 * l_ms_step + 0.5 * l_ms_dir
        loss = (l_metric + 0.8 * l_suff + 0.1 * l_com.mean() + 2.0 * l_ent
                + leak * l_leak + subspace * l_adv + multistep_dg * l_ms)
        opt.zero_grad(); loss.backward(); opt.step()
        hist.append([l_metric.item(), l_suff.item(), l_com.mean().item()])
        if log and (it + 1) % log == 0:
            print(f"  S3 {it+1:4d}/{steps} metric={l_metric.item():.4f} suff={l_suff.item():.4f} "
                  f"com={l_com.mean().item():.4f}")
    return np.array(hist)


def stage4(m, data, rng, steps=150, bs=64, lr=2e-4, log=50,
           intent_local=0.0, intent_goal=0.0, sadl=0.0,
           roll_w=0.0, roll_policy_w=0.0, roll_k=4, roll_chunk=4, roll_noreg=False,
           roll_sg=False, local_detach=False, shuffle_intent_do=False,
           no_priv_state=False, causal_self=False, cont_act=0.0, s4_stable=False):
    """联合微调：度量回灌到物层预测损失。

    s4_stable=True（v1.6 零特权 S4 稳定化）：
    - 冻结 m.meaning 与 m.goal_proj，防止无状态锚定时通过旋转义度量来逃避 l_pred 捷径；
    - 轻权重象层保真项（Lift + Σ），防止 S4 微调 enc 时拉坏 κ2/κ3；
    - 保守 lr*0.5 + 梯度裁剪 clip_grad_norm_(1.0)。
    """
    has_intent = getattr(m, "intent", None) is not None
    has_cont_act = getattr(m, "cont_act", None) is not None
    has_roll = getattr(m, "roll", None) is not None
    has_ens = getattr(m, "pred_ens", None) is not None
    has_act_idm = getattr(m, "act_idm", None) is not None
    for p in m.parameters():
        p.requires_grad_(True)
    if s4_stable:
        for p in list(m.meaning.parameters()) + list(m.goal_proj.parameters()):
            p.requires_grad_(False)
    trainable = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=(lr * 0.5 if s4_stable else lr))
    for it in range(steps):
        b = data.batch(bs, rng)
        s, h_feat = m.enc.forward_with_feat(b["o"])
        m.meaning.update_stats(s)
        m.fsq.update_form_stats(m.fsq.quantize(s))
        s_t = m.enc(b["o2"]) if roll_noreg else m.enc_t(b["o2"])
        s_g = m.enc_t(b["og"]).detach()
        p = m.pred(s, b["a"])
        gf = m.goal_feat(b["s"], b["goal"], latent=s, goal_latent=s_g)
        alpha = m.meaning.alpha(s, gf)
        s_tgt = s_t if roll_noreg else s_t.detach()
        l_pred = (m.meaning.dist(p, s_tgt, alpha) ** 2).mean()
        if has_ens:
            s_det = s.detach()
            t_det = s_tgt.detach()
            al_det = alpha.detach()
            for p_net in m.pred_ens:
                mask = (torch.rand(bs, device=DEV) < 0.8).float()
                err = m.meaning.dist(p_net(s_det, b["a"]), t_det, al_det) ** 2
                l_pred = l_pred + (err * mask).sum() / mask.sum().clamp_min(1.0)
        l_v = vicreg(s)
        l_rd = torch.zeros((), device=DEV) if no_priv_state else F.mse_loss(m.readout(s), b["s"])
        loss = l_pred + (0.0 if roll_noreg else 0.5) * l_v + (0.0 if no_priv_state else 0.3) * l_rd
        if s4_stable:
            z_st, _ = m.fsq(s)
            z2_q = m.fsq.quantize(s_tgt.detach())
            l_form_keep = (F.mse_loss(m.lift(z_st), s.detach())
                           + F.mse_loss(m.sigma(z_st, do_onehot(b["do"])), z2_q))
            loss = loss + 0.1 * l_form_keep
        if causal_self:
            w_pix = 1.0 + 10.0 * (b["o"] > 0.05).float() + 20.0 * (b["o2"] - b["o"]).abs()
            l_rec = ((m.dec(s) - b["o"]).pow(2) * w_pix).mean()
            l_aidm = F.mse_loss(m.act_idm(torch.cat([s, m.enc(b["o2"])], -1)), b["a"] / DOM.U_MAX) if has_act_idm else torch.zeros((), device=DEV)
            perm = torch.randperm(bs, device=DEV)
            p_neg = m.pred(s.detach(), b["a"][perm])
            d_pos = (p - s_tgt).pow(2).mean(dim=1)
            d_neg = (p_neg - s_tgt).pow(2).mean(dim=1)
            l_cf = F.relu(d_pos - d_neg + 0.08).mean()
            loss = loss + 0.2 * l_rec + 0.2 * l_aidm + 0.3 * l_cf
        if has_intent and (intent_local > 0 or intent_goal > 0):
            l_il, l_ig, _, _ = intent_losses(m, b, s, local_detach=local_detach,
                                             shuffle_do=shuffle_intent_do)
            loss = loss + intent_local * l_il + intent_goal * l_ig
        if has_cont_act and cont_act > 0:
            l_ca = m.cont_act.nll(s, s_g - s, b["prev_a"] / DOM.U_MAX, b["a"] / DOM.U_MAX)
            loss = loss + cont_act * l_ca
        if sadl > 0:
            sb = sadl_bridge(h_feat, s, demand_fn=vicreg)
            loss = loss + sadl * sb["loss"]
        if has_roll and (roll_w > 0 or roll_policy_w > 0):
            l_r, _ = roll_losses(m, data, rng, bs, roll_k, roll_chunk, roll_w, roll_policy_w,
                                 stop_grad=roll_sg)
            loss = loss + l_r
        opt.zero_grad(); loss.backward()
        if s4_stable:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        m.ema_update()
    for p in m.parameters():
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
    if m.fsq.f_stats_n.item() == 0:
        m.fsq.update_form_stats(z, momentum=0.0)
    z2 = m.fsq.quantize(s2)
    zp = m.fsq.quantize(p)
    s_rec = m.lift(z)
    o_rec = m.dec(s_rec)
    s_g = m.enc_t(b["og"])
    gf = m.goal_feat(b["s"], b["goal"], latent=s, goal_latent=s_g)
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
    d_pred = m.meaning.dist(p, s_g, alpha)
    d_true = m.meaning.dist(s2, s_g, alpha)
    k4 = ((d_pred - d_true).abs() / (d_true.abs() + 1e-6)).mean().item()
    rho = _spearman(d_pred.cpu().numpy(), d_true.cpu().numpy())
    ent = m.meaning.spectrum_entropy(alpha).mean().item()
    # 象层守恒补测：谱熵只测分布，测不出幅度塌缩与整体旋转（理论 §2.1 命题 1 注）
    z_norm = float(s.norm(dim=1).mean())
    z_std = float(s.std(dim=0).mean())
    z_mean_norm = float(s.mean(0).norm())
    # 象层 FSQ 码本使用率 / 困惑度 / 活跃维度 / 同码等价类内任务代价方差
    z_np = np.round(z.cpu().numpy(), 4)
    uniq_codes, inv_idx, counts = np.unique(z_np, axis=0, return_inverse=True, return_counts=True)
    probs = counts / counts.sum()
    fsq_unique_codes = int(len(uniq_codes))
    fsq_usage_ratio = float(fsq_unique_codes / max(len(z_np), 1))
    fsq_perplexity = float(np.exp(-(probs * np.log(probs + 1e-12)).sum()))
    fsq_active_dims = int(sum(len(np.unique(z_np[:, j])) > 1 for j in range(z_np.shape[1])))
    d_task_np = torch.norm(b["s"][:, 2:4] - b["goal"], dim=1).cpu().numpy()
    eq_stds = [float(d_task_np[inv_idx == ci].std()) for ci, cnt in enumerate(counts) if cnt >= 2]
    fsq_equiv_cost_std = float(np.mean(eq_stds)) if eq_stds else 0.0
    fsq_equiv_cost_ratio = float(fsq_equiv_cost_std / (float(d_task_np.std()) + 1e-8))
    # v1.6 规范不变象距离自检：对 z 施加 Sim(zd) 变换（正交旋转 Q + 缩放 3.7 + 平移）检验严格不变性
    z_sig = m.sigma(z, do_onehot(b["do"]))
    form_gauge_k3 = float(m.fsq.dist_form_gauge(z_sig, zp).mean()
                          / (m.fsq.gauge_norm(z).norm(dim=-1).mean() + 1e-8))
    zd = z.shape[1]
    z_cpu = z.detach().cpu().float()
    z2_cpu = z2.detach().cpu().float()
    def _d_form_batch(x_ref, a, b_vec, gamma=1.0):
        mu = x_ref.mean(0)
        xc = x_ref - mu
        cov = (xc.T @ xc) / max(x_ref.shape[0] - 1, 1)
        vals, vecs = torch.linalg.eigh(cov)
        vp = vals.clamp_min(0.0)
        inv_s = (vecs * (vp + gamma * vp.mean().clamp_min(1e-8)).rsqrt().unsqueeze(0)) @ vecs.T
        return (((a - mu) - (b_vec - mu)) @ inv_s).norm(dim=-1)
    g_gen = torch.Generator().manual_seed(42)
    Q_rand, _ = torch.linalg.qr(torch.randn(zd, zd, generator=g_gen))
    shift = torch.randn(1, zd, generator=g_gen) * 2.5
    d_orig = _d_form_batch(z_cpu, z_cpu, z2_cpu)
    d_sim = _d_form_batch(3.7 * (z_cpu @ Q_rand) + shift,
                          3.7 * (z_cpu @ Q_rand) + shift,
                          3.7 * (z2_cpu @ Q_rand) + shift)
    gauge_invariance_err = float(((d_orig - d_sim).abs() / (d_orig.abs() + 1e-6)).max())
    # 义泄漏率 κ_leak（闭式线性岭回归探针 s -> [p_a, p_b]，兼容普通与 --no_priv_state 模型）
    S_cpu = s.detach().cpu().double()
    S_c = S_cpu - S_cpu.mean(0, keepdim=True)
    Y_cpu = b["s"].detach().cpu().double()
    Y_c = Y_cpu - Y_cpu.mean(0, keepdim=True)
    reg = 1e-2 * torch.eye(S_c.shape[1], dtype=torch.float64)
    J_probe = torch.linalg.solve(S_c.T @ S_c + reg, S_c.T @ Y_c).T   # (4, D)
    W_cpu = m.meaning.atoms().detach().cpu().double()                # (D, K)
    sens = (J_probe @ W_cpu).pow(2).T                                # (K, 4)
    share_a = ((sens[:, 0] + sens[:, 1]) / (sens.sum(1) + 1e-9)).numpy()
    kappa_leak = float((alpha.detach().cpu().numpy() * share_a[None, :]).sum(axis=1).mean())

    kk = [min(max(x, 0.0), 1.0) for x in (k1, k2, k3, k4)]
    K = float(np.exp(-(0.2 * kk[0] + 0.2 * kk[1] + 0.3 * kk[2] + 0.3 * kk[3])))
    out = dict(kappa1=k1, kappa1_raw=k1_raw, kappa2=k2, kappa3=k3, kappa4=k4,
               kappa_leak=kappa_leak, spearman=rho, K=K, spec_entropy=ent,
               z_norm=z_norm, z_std=z_std, z_mean_norm=z_mean_norm,
               fsq_unique_codes=fsq_unique_codes, fsq_usage_ratio=fsq_usage_ratio,
               fsq_perplexity=fsq_perplexity, fsq_active_dims=fsq_active_dims,
               fsq_equiv_cost_std=fsq_equiv_cost_std, fsq_equiv_cost_ratio=fsq_equiv_cost_ratio,
               form_gauge_k3=form_gauge_k3, gauge_invariance_err=gauge_invariance_err)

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

    # ---- v1.6 连续动作头诊断（如果模型带 cont_act）----
    if getattr(m, "cont_act", None) is not None:
        mu_ca, ls_ca = m.cont_act(s, s_g - s, b["prev_a"] / DOM.U_MAX)
        tgt_a = b["a"] / DOM.U_MAX
        ca_l1 = float(F.l1_loss(mu_ca, tgt_a))
        ca_cos = float(F.cosine_similarity(mu_ca, tgt_a, dim=-1).mean())
        out.update(cont_act_l1=ca_l1, cont_act_cos=ca_cos,
                   cont_act_std=float(ls_ca.exp().mean()))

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
    prev_a = torch.zeros(1, 2, dtype=torch.float32, device=DEV)    # 连续动作头前驱动作（归一化）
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
                         goal32.view(1, 2), latent=s, goal_latent=s_g)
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
        elif mode in ("cont_direct", "cont_guarded", "cont_guarded_roll"):
            # v1.6 连续动作头部署（彻底消除 33 符号 ≈11° 量化误差）
            if mode == "cont_direct":
                mu_ca, _ = m.cont_act(s, s_g - s, prev_a)
                u = (mu_ca[0] * DOM.U_MAX).clamp(-DOM.U_MAX, DOM.U_MAX)
            else:
                A = m.cont_act.sample_candidates(s, s_g - s, prev_a, k=8, u_max=DOM.U_MAX)
                if mode == "cont_guarded_roll" and getattr(m, "roll", None) is not None:
                    rep = A.unsqueeze(1).repeat(1, m.roll.k, 1)
                    p = m.roll(s.expand(len(A), -1), rep)
                else:
                    p = m.pred(s.expand(len(A), -1), A)
                c = m.meaning.dist(p, s_g.expand(len(A), -1), alpha.expand(len(A), -1))
                u = A[int(c.argmin())]
            prev_a = (u / DOM.U_MAX).view(1, 2).detach()
        elif mode == "guarded_form_gauge":
            # v1.6 规范不变象距离入回路：象层 Σ(z, do) 直接用 Sim(zd) 规范不变象距离
            # d_form_gauge(Σ(z, do), FSQ(s_g)) 粗选 top-8（不经 Lift，跨种子旋转/缩放不变），
            # 再由物层预测器 + 义尺度 d_g 复核。
            z0 = m.fsq.quantize(s)
            zg = m.fsq.quantize(s_g)
            z_next = m.sigma(z0.expand(N_DO, -1), do_onehot(torch.arange(N_DO, device=DEV)))
            c_fg = m.fsq.dist_form_gauge(z_next, zg.expand(N_DO, -1))
            top = c_fg.argsort()[:8]
            A = T(np.stack([DOM.do_to_action(int(i)) for i in top]), dtype=torch.float32)
            p = m.pred(s.expand(8, -1), A)
            c = m.meaning.dist(p, s_g.expand(8, -1), alpha.expand(8, -1))
            sym = int(top[int(c.argmin())])
            u = T(DOM.do_to_action(sym), dtype=torch.float32)
            prev = torch.full((1,), sym, dtype=torch.long, device=DEV)
        elif mode in ("cont_sigma", "guarded_sigma_roll"):
            # v1.6 纯三源连续动作精修 / 多步象层推演（零脚本动作头监督）：
            #   cont_sigma        : 象层 Σ 粗选 top-4 方向 -> 在连续动作空间展开 16 个局部连续扰动 -> pred + d_g 复核
            #   guarded_sigma_roll: 象层 Σ 选 top-8 方向 -> RolloutPredictor K 步循环推演 -> 多步 d_g 复核
            z0 = m.fsq.quantize(s)
            z_all = z0.expand(N_DO, -1)
            oh = do_onehot(torch.arange(N_DO, device=DEV))
            s_lift = m.lift(m.sigma(z_all, oh))
            c_sig = m.meaning.dist(s_lift, s_g.expand(N_DO, -1), alpha.expand(N_DO, -1))
            if mode == "guarded_sigma_roll" and getattr(m, "roll", None) is not None:
                top = c_sig.argsort()[:8]
                A = T(np.stack([DOM.do_to_action(int(i)) for i in top]), dtype=torch.float32)
                rep = A.unsqueeze(1).repeat(1, m.roll.k, 1)
                p = m.roll(s.expand(len(A), -1), rep)
                c = m.meaning.dist(p, s_g.expand(len(A), -1), alpha.expand(len(A), -1))
                u = A[int(c.argmin())]
            else:
                top4 = c_sig.argsort()[:4]
                base_A = T(np.stack([DOM.do_to_action(int(i)) for i in top4]), dtype=torch.float32)
                # 围绕 4 个粗方向各展开 3 个局部连续角度/幅度微调（±6° 旋转 + 幅度微调），共 16 个连续候选
                cands = [base_A]
                for ang in (-0.11, 0.11):
                    ca, sa = float(np.cos(ang)), float(np.sin(ang))
                    rot = torch.stack([base_A[:, 0] * ca - base_A[:, 1] * sa,
                                       base_A[:, 0] * sa + base_A[:, 1] * ca], dim=-1)
                    cands.append(rot.clamp(-DOM.U_MAX, DOM.U_MAX))
                cands.append((base_A * 0.75).clamp(-DOM.U_MAX, DOM.U_MAX))
                A = torch.cat(cands, dim=0)
                p = m.pred(s.expand(len(A), -1), A)
                c = m.meaning.dist(p, s_g.expand(len(A), -1), alpha.expand(len(A), -1))
                u = A[int(c.argmin())]
            prev_a = (u / DOM.U_MAX).view(1, 2).detach()
        elif mode in ("guarded_sigma", "guarded_sigma2", "guarded_hybrid"):
            # 象层 Σ 入回路：用 FSQ + Σ 推演在 33 个 do 上筛选 top-k 候选，再用物层 pred + d_g 复核
            # 与 guarded(k=8) 同预算对照，验证“象层是否能替代脚本专家意图头提供候选池”。
            z0 = m.fsq.quantize(s)
            z_all = z0.expand(N_DO, -1)
            oh = do_onehot(torch.arange(N_DO, device=DEV))
            z1 = m.sigma(z_all, oh)
            if mode == "guarded_sigma2":
                z1 = m.sigma(z1, oh)
            s_lift = m.lift(z1)
            c_sig = m.meaning.dist(s_lift, s_g.expand(N_DO, -1), alpha.expand(N_DO, -1))
            if mode == "guarded_hybrid" and getattr(m, "intent", None) is not None:
                logits = m.intent(s, s_g - s, prev)
                cand_sig = c_sig.argsort()[:4].tolist()
                cand_int = logits[0].topk(4).indices.tolist()
                cand = list(dict.fromkeys(cand_sig + cand_int))
                top = torch.as_tensor(cand, dtype=torch.long, device=DEV)
            else:
                top = c_sig.argsort()[:8]
            k_eff = len(top)
            A = T(np.stack([DOM.do_to_action(int(i)) for i in top]), dtype=torch.float32)
            p = m.pred(s.expand(k_eff, -1), A)
            c = m.meaning.dist(p, s_g.expand(k_eff, -1), alpha.expand(k_eff, -1))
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
    # 规范化/白化统计（用模型 buffer；若尚未初始化则从 data 现场拟合）
    wn = getattr(m.meaning, "z_stats_n", None)
    need_z = any(x in modes for x in ("euclid_white", "euclid_gauge")) or m.meaning.metric in ("white", "gauge")
    if need_z and (wn is None or wn.item() == 0):
        b0 = data.batch(1024, rng)
        with torch.no_grad():
            m.meaning.update_stats(m.enc(b0["o"]), momentum=0.0)
    fn = getattr(m.fsq, "f_stats_n", None)
    if "form_gauge" in modes and (fn is None or fn.item() == 0):
        b0 = data.batch(1024, rng)
        with torch.no_grad():
            m.fsq.update_form_stats(m.fsq.quantize(m.enc(b0["o"])), momentum=0.0)
    for _ in range(n_states):
        st, goal, th = DOM.random_start(rng)
        s = m.enc(DOM.obs_of(st, th).to(DEV))
        s_g = m.enc_t(DOM.obs_of(np.concatenate([st[0:2], goal]), th, goal).to(DEV))
        al = m.meaning.alpha(s, m.goal_feat(T(st, dtype=torch.float32).view(1, 4),
                                           T(goal, dtype=torch.float32).view(1, 2),
                                           latent=s, goal_latent=s_g))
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
            elif mode == "euclid_gauge":
                c = m.meaning.dist_euclid_gauge(p, s_g.expand_as(p))
            elif mode == "form_gauge":
                zp = m.fsq.quantize(p)
                zg = m.fsq.quantize(s_g).expand_as(zp)
                c = m.fsq.dist_form_gauge(zp, zg)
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
        gf = m.goal_feat(T(st, dtype=torch.float32).view(1, 4), goal32.view(1, 2),
                         latent=s, goal_latent=s_g)
        alpha = m.meaning.alpha(s, gf)
        p = m.pred(s.expand(N_DO, -1), A33)
        if cost == "wxy":
            c = m.meaning.dist(p, s_g.expand(N_DO, -1), alpha.expand(N_DO, -1))
        elif cost == "form_gauge":
            zp = m.fsq.quantize(p)
            zg = m.fsq.quantize(s_g).expand_as(zp)
            c = m.fsq.dist_form_gauge(zp, zg)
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


def _auroc(y_true, y_score):
    """纯 NumPy AUROC（y_true ∈ {0,1}，越高代表正类风险越高）。"""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


@torch.no_grad()
def _corrupt_obs(o, rng, noise_std=0.25, occlude=True):
    """物的抵抗：给观测加高斯噪声与局部方块遮挡。"""
    x = o.clone()
    if noise_std > 0:
        x = x + torch.as_tensor(rng.normal(0.0, noise_std, size=tuple(x.shape)),
                                dtype=x.dtype, device=x.device)
    if occlude:
        H, W = x.shape[-2], x.shape[-1]
        bh, bw = max(H // 4, 4), max(W // 4, 4)
        y0 = int(rng.integers(0, max(H - bh, 1)))
        x0 = int(rng.integers(0, max(W - bw, 1)))
        x[..., y0:y0 + bh, x0:x0 + bw] = 0.0
    return x.clamp(0.0, 1.0)


@torch.no_grad()
def failure_eval(m, n_ep=60, seed=456, mode="guarded_sigma",
                 obs_noise=0.25, act_noise=0.025):
    """义可失败 & 物的抵抗评测：
    1) clean       : 正常可达目标，计算失败预测 AUROC 与 Risk-Coverage（选择性成功率曲线）；
    2) obs_noise   : 观测噪声 + 25% 遮挡（物层抵抗）；
    3) act_noise   : 执行期动作扰动（动力学抵抗）；
    4) infeasible  : 不可行/物理越界目标（目标锁死墙角/异常目标图），测不可行检出 AUROC 与自动拒答率。
    """
    m.eval()
    rng = np.random.default_rng(seed)
    starts = [DOM.random_start(rng) for _ in range(n_ep)]
    A33 = T(np.stack([DOM.do_to_action(i) for i in range(N_DO)]), dtype=torch.float32)
    DO33 = torch.arange(N_DO, device=DEV)

    def run_scenario(kind):
        succs, u_mat, u_frm, u_ens, u_tot = [], [], [], [], []
        for idx, (st0, gl0, th) in enumerate(starts):
            st = st0.copy()
            gl = gl0.copy()
            if kind == "infeasible":
                # 不可行目标：目标置于物理越界角外或方块与目标严重异常（物理 40 步不可达）
                gl = np.array([0.99, 0.99], dtype=np.float64)
            goal32 = T(gl, dtype=torch.float32)
            prev = torch.full((1,), N_DO, dtype=torch.long, device=DEV)
            ep_m, ep_f, ep_e, ep_t = [], [], [], []
            ok = False
            for step in range(40):
                o = DOM.obs_of(st, th).to(DEV)
                og = DOM.obs_of(np.concatenate([st[0:2], gl]), th, gl).to(DEV)
                if kind == "obs_noise":
                    o = _corrupt_obs(o, rng, noise_std=obs_noise, occlude=True)
                elif kind == "infeasible":
                    # 目标图加入明显物理矛盾（反相/空目标干扰）检验三源是否能识别异常
                    og = _corrupt_obs(1.0 - og, rng, noise_std=0.20, occlude=False)
                s = m.enc(o)
                s_g = m.enc_t(og)
                gf = m.goal_feat(T(st, dtype=torch.float32).view(1, 4),
                                 goal32.view(1, 2), latent=s, goal_latent=s_g)
                alpha = m.meaning.alpha(s, gf)
                # 候选动作生成（按 mode 选择）
                if mode == "guarded" and getattr(m, "intent", None) is not None:
                    logits = m.intent(s, s_g - s, prev)
                    top = logits[0].topk(8).indices
                elif mode == "guarded_hybrid" and getattr(m, "intent", None) is not None:
                    z0 = m.fsq.quantize(s).expand(N_DO, -1)
                    s_lift = m.lift(m.sigma(z0, do_onehot(DO33)))
                    c_sig = m.meaning.dist(s_lift, s_g.expand(N_DO, -1), alpha.expand(N_DO, -1))
                    logits = m.intent(s, s_g - s, prev)
                    cand = list(dict.fromkeys(c_sig.argsort()[:4].tolist() + logits[0].topk(4).indices.tolist()))
                    top = torch.as_tensor(cand, dtype=torch.long, device=DEV)
                else:
                    # guarded_sigma（纯象层 Σ top-8，不依赖意图头）
                    z0 = m.fsq.quantize(s).expand(N_DO, -1)
                    s_lift = m.lift(m.sigma(z0, do_onehot(DO33)))
                    c_sig = m.meaning.dist(s_lift, s_g.expand(N_DO, -1), alpha.expand(N_DO, -1))
                    top = c_sig.argsort()[:8]
                A_cand = A33[top]
                unc = m.assess_uncertainty(o, s, s_g, alpha, A_cand, do_idx=top, og=og)
                ep_m.append(unc["u_matter"] + unc["u_goal_matter"]); ep_f.append(unc["u_form"])
                ep_e.append(unc["u_ens"]); ep_t.append(unc["u_total"])
                p = m.pred(s.expand(len(top), -1), A_cand)
                c = m.meaning.dist(p, s_g.expand(len(top), -1), alpha.expand(len(top), -1))
                sym = int(top[int(c.argmin())])
                prev = torch.full((1,), sym, dtype=torch.long, device=DEV)
                au = np.asarray(DOM.do_to_action(sym), dtype=np.float64)
                if kind == "act_noise":
                    au = np.clip(au + rng.normal(0.0, act_noise, size=2), -DOM.U_MAX, DOM.U_MAX)
                st = DOM.step_state(st, au)
                if kind != "infeasible" and np.linalg.norm(st[2:4] - gl) < DOM.GOAL_TOL:
                    ok = True
                    break
            succs.append(int(ok))
            # 用前 5 步平均不确定性作为早期可弃权决策信号（不需要等失败后再事后诸葛亮）
            h_early = min(5, len(ep_t))
            u_mat.append(float(np.mean(ep_m[:h_early])))
            u_frm.append(float(np.mean(ep_f[:h_early])))
            u_ens.append(float(np.mean(ep_e[:h_early])))
            u_tot.append(float(np.mean(ep_t[:h_early])))
        return dict(
            success=float(np.mean(succs)),
            succ_list=succs,
            u_matter=float(np.mean(u_mat)),
            u_form=float(np.mean(u_frm)),
            u_ens=float(np.mean(u_ens)),
            u_total=float(np.mean(u_tot)),
            raw=dict(u_matter=u_mat, u_form=u_frm, u_ens=u_ens, u_total=u_tot),
        )

    clean = run_scenario("clean")
    obs_n = run_scenario("obs_noise")
    act_n = run_scenario("act_noise")
    infeas = run_scenario("infeasible")

    # 1) 正常局失败预测 AUROC 与 Risk-Coverage（按 u_total 从低到高保留 coverage 比例）
    y_fail = [1 - s for s in clean["succ_list"]]
    rc = {}
    order = np.argsort(clean["raw"]["u_total"])
    for cov in (1.0, 0.85, 0.70, 0.50):
        k_keep = max(1, int(round(cov * n_ep)))
        rc[f"cov_{int(cov*100)}"] = float(np.mean([clean["succ_list"][i] for i in order[:k_keep]]))

    # 2) 以正常局 90% 分位作为自动弃权阈值 tau_90（即正常局 10% 误拒），检验 OOD/不可行目标拒答率
    tau_90 = float(np.quantile(clean["raw"]["u_total"], 0.90))
    tau_m90 = float(np.quantile(clean["raw"]["u_matter"], 0.90))
    tau_f90 = float(np.quantile(clean["raw"]["u_form"], 0.90))
    tau_e90 = float(np.quantile(clean["raw"]["u_ens"], 0.90))

    def ood_stats(sc):
        y_ood = [0] * n_ep + [1] * n_ep
        return dict(
            success=sc["success"],
            u_matter=sc["u_matter"], u_form=sc["u_form"], u_ens=sc["u_ens"], u_total=sc["u_total"],
            abstain_rate_90=float(np.mean(np.asarray(sc["raw"]["u_total"]) > tau_90)),
            abstain_by_source=dict(
                matter=float(np.mean(np.asarray(sc["raw"]["u_matter"]) > tau_m90)),
                form=float(np.mean(np.asarray(sc["raw"]["u_form"]) > tau_f90)),
                meaning_ens=float(np.mean(np.asarray(sc["raw"]["u_ens"]) > tau_e90)),
            ),
            auroc_total=_auroc(y_ood, clean["raw"]["u_total"] + sc["raw"]["u_total"]),
            auroc_matter=_auroc(y_ood, clean["raw"]["u_matter"] + sc["raw"]["u_matter"]),
            auroc_form=_auroc(y_ood, clean["raw"]["u_form"] + sc["raw"]["u_form"]),
            auroc_ens=_auroc(y_ood, clean["raw"]["u_ens"] + sc["raw"]["u_ens"]),
        )

    out = dict(
        mode=mode,
        tau_90=tau_90,
        clean=dict(
            success=clean["success"],
            u_matter=clean["u_matter"], u_form=clean["u_form"],
            u_ens=clean["u_ens"], u_total=clean["u_total"],
            fail_auroc_total=_auroc(y_fail, clean["raw"]["u_total"]),
            fail_auroc_ens=_auroc(y_fail, clean["raw"]["u_ens"]),
            fail_auroc_form=_auroc(y_fail, clean["raw"]["u_form"]),
            risk_coverage=rc,
        ),
        obs_noise=ood_stats(obs_n),
        act_noise=ood_stats(act_n),
        infeasible=ood_stats(infeas),
    )
    print(f"  [failure/{mode}] clean={clean['success']:.2f} (RC85={rc['cov_85']:.2f}, RC70={rc['cov_70']:.2f}, "
          f"fail_AUC={out['clean']['fail_auroc_total']:.2f}) | "
          f"obs_noise={obs_n['success']:.2f} (abstain={out['obs_noise']['abstain_rate_90']:.2f}, AUC={out['obs_noise']['auroc_total']:.2f}) | "
          f"act_noise={act_n['success']:.2f} | "
          f"infeasible_abstain={out['infeasible']['abstain_rate_90']:.2f} (AUC={out['infeasible']['auroc_total']:.2f})")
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
    ap.add_argument("--metric", choices=["learned", "white", "gauge"], default="learned",
                    help="义尺度坐标系：learned=原始潜空间（默认）；white=硬白化；gauge=Tikhonov 阻尼规范不变（Sim(D)不变且不放大噪声）")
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
    ap.add_argument("--ckpt", default="",
                    help="--ablate-only 加载的 checkpoint 路径（默认依次尝试 results/model.pt, results/model_main.pt）")
    ap.add_argument("--shuffle_intent_do", action="store_true",
                    help="消融：训练意图头时 batch 内随机打乱 do 标签，验证 guarded 增益是否来自脚本专家监督")
    ap.add_argument("--no_priv_goal", action="store_true",
                    help="消融：goal_feat 不使用真值 state[:,2:4]，改由 readout(s)[:,2:4] 估计")
    ap.add_argument("--no_priv_state", action="store_true",
                    help="纯观测无特权模式：训练与部署全程移除真值 state 监督（关 readout/suff 真值回归，goal_feat 走纯潜 goal_proj）")
    ap.add_argument("--ens", type=int, default=1,
                    help="预测器集成数量（>1 启用多预测器分歧以实现“义可失败”）")
    ap.add_argument("--eval_failure", action="store_true",
                    help="启用物的抵抗（噪声/遮挡/动作扰动）与义可失败（Risk-Coverage/不可行目标拒答）评测")
    ap.add_argument("--causal_self", action="store_true",
                    help="纯自监督因果显著性（零真值状态监督）：前景/帧差加权重建 + 本体连续 IDM + 反事实动作对比 + S3 单步进展对齐")
    ap.add_argument("--cont_act", type=float, default=0.0,
                    help="v1.6 连续动作头高斯 NLL 权重（>0 启用 ContinuousActionHead，消除 33 符号 11° 量化误差）")
    ap.add_argument("--multistep_dg", type=float, default=0.0,
                    help="v1.6 S3 多步义尺度对齐权重（需配 --roll_w > 0 与 --roll_sg，在 K 步推演终点学习 d_g 而不旋转编码器）")
    ap.add_argument("--s4_stable", action="store_true",
                    help="v1.6 零特权 S4 稳定化：S4 冻结义层+象层保真+梯度裁剪，结束后执行轻量 S3b 义层再校准")
    ap.add_argument("--slow_feat", type=float, default=0.0,
                    help="v2.0 S1 慢特征+时间拓扑反折叠正则权重（零特权，抑制无锚定编码器非线性折叠 ρ_euc < 0）")
    ap.add_argument("--val_ratio", type=float, default=0.0,
                    help="v2.0 按 episode 切分独立验证集比例（默认 0.0 兼容旧评测；>0 时 evaluate 与安全阈值在 val 上计算）")
    ap.add_argument("--save_bundle", type=str, default="",
                    help="v2.0 导出自描述 Checkpoint Bundle 目录（含 config.json / weights.pt / gauge_stats.pt / manifest.json）")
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
    full_data = Data(args.episodes, seed=args.seed)
    if args.val_ratio > 0:
        n_eps = full_data.n // EP_LEN
        n_val = max(1, int(round(n_eps * args.val_ratio)))
        perm = rng.permutation(n_eps)
        data = full_data.slice_episodes(perm[:-n_val])
        val_data = full_data.slice_episodes(perm[-n_val:])
        print(f"[data] train 转移数 = {data.n} ({n_eps - n_val} eps) | val 转移数 = {val_data.n} ({n_val} eps)")
    else:
        data = full_data
        val_data = full_data
        print(f"[data] 转移数 = {data.n}")

    with_roll = bool(args.roll_w > 0 or args.roll_policy_w > 0)
    m = WXYJEPA(clip_metric=bool(args.clip), cin=DOM.cin, obs=DOM.obs,
                with_intent=bool(args.intent_local > 0 or args.intent_goal > 0),
                with_roll=with_roll, roll_k=args.roll_k, roll_chunk=args.roll_chunk,
                metric=args.metric, n_ens=args.ens, with_causal_self=bool(args.causal_self),
                with_cont_act=bool(args.cont_act > 0))
    m.use_contact_cost = bool(args.contact > 0)
    m.no_priv_goal = bool(args.no_priv_goal)
    m.no_priv_state = bool(args.no_priv_state)
    if args.ablate_only:
        cands = [args.ckpt] if args.ckpt else ["results/model.pt", "results/model_main.pt"]
        ckpt_path = next((p for p in cands if p and os.path.exists(p)), None)
        if ckpt_path is None:
            raise FileNotFoundError(f"--ablate-only 未找到 checkpoint，请通过 --ckpt 指定（已尝试 {cands}）")
        m.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False), strict=False)
        print(f"[ablate-only] loaded {ckpt_path}")
    m = m.to(DEV)

    print("[S1] 物层自监督")
    h1 = stage1(m, data, rng, steps=args.s1, factor=args.factor,
                intent_local=args.intent_local, intent_goal=args.intent_goal, sadl=args.sadl,
                roll_w=args.roll_w, roll_policy_w=args.roll_policy_w,
                roll_k=args.roll_k, roll_chunk=args.roll_chunk, roll_noreg=args.roll_noreg,
                roll_sg=args.roll_sg, local_detach=args.intent_local_detach,
                shuffle_intent_do=args.shuffle_intent_do,
                no_priv_state=args.no_priv_state, causal_self=args.causal_self,
                cont_act=args.cont_act, slow_feat=args.slow_feat)
    print("[S2] 象层接地")
    h2 = stage2(m, data, rng, steps=args.s2, contact=args.contact)
    print("[S3] 义层对齐")
    h3 = stage3(m, data, rng, steps=args.s3, sparse=args.sparse, leak=args.leak,
                subspace=args.subspace, no_priv_state=args.no_priv_state,
                causal_self=args.causal_self, multistep_dg=args.multistep_dg,
                roll_k=args.roll_k, roll_chunk=args.roll_chunk)
    if args.s4 > 0:
        print("[S4] 联合微调（度量回灌）" + (" [s4_stable]" if args.s4_stable else ""))
        stage4(m, data, rng, steps=args.s4,
               intent_local=args.intent_local, intent_goal=args.intent_goal, sadl=args.sadl,
               roll_w=args.roll_w, roll_policy_w=args.roll_policy_w,
               roll_k=args.roll_k, roll_chunk=args.roll_chunk, roll_noreg=args.roll_noreg,
               roll_sg=args.roll_sg, local_detach=args.intent_local_detach,
               shuffle_intent_do=args.shuffle_intent_do,
               no_priv_state=args.no_priv_state, causal_self=args.causal_self,
               cont_act=args.cont_act, s4_stable=args.s4_stable)
        if args.s4_stable:
            s3b_steps = max(100, args.s3 // 4)
            print(f"[S3b] 轻量义层再校准 ({s3b_steps} steps)")
            stage3(m, data, rng, steps=s3b_steps, lr=5e-4, sparse=args.sparse, leak=args.leak,
                   subspace=args.subspace, no_priv_state=args.no_priv_state,
                   causal_self=args.causal_self, multistep_dg=args.multistep_dg,
                   roll_k=args.roll_k, roll_chunk=args.roll_chunk)

    res = dict(args=vars(args))
    res["kappa"] = evaluate(m, val_data, rng)
    print("[metrics]", json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                   for k, v in res["kappa"].items()}))
    # 逐帧规划/排序为 batch=1 串行步进：若训练在 MPS 上，切回 CPU 可避免 GPU 同步瓶颈
    if DEV.type == "mps":
        DEV = torch.device("cpu")
        m = m.to(DEV)
    res["ranking"] = ranking_eval(m, val_data, rng,
                                  modes=("wxy", "euclid", "euclid_white", "euclid_gauge", "form_gauge", "oracle"))
    modes = ("wxy", "symbolic", "guarded_sigma", "guarded_form_gauge", "cont_sigma",
             "euclid_h3", "euclid_h8", "oracle")
    if getattr(m, "intent", None) is not None:
        modes = modes + ("direct", "guarded", "guarded_hybrid")
    if getattr(m, "cont_act", None) is not None:
        modes = modes + ("cont_direct", "cont_guarded")
    if with_roll:
        modes = modes + ("roll_wxy_h4", "roll_wxy_h8", "roll_euclid_h4", "roll_euclid_h8",
                         "roll_policy", "roll_policy_exec", "guarded_sigma_roll")
        if getattr(m, "intent", None) is not None:
            modes = modes + ("guarded_roll",)
        if getattr(m, "cont_act", None) is not None:
            modes = modes + ("cont_guarded_roll",)
    res["plan"] = plan_eval(m, modes=modes)
    res["greedy"] = plan_eval(m, n_ep=60,
                              modes=("greedy_wxy", "greedy_form_gauge", "greedy_euclid", "greedy_oracle"))
    if args.eval_failure or args.ens > 1:
        f_modes = ["guarded_sigma"]
        if getattr(m, "intent", None) is not None:
            f_modes.append("guarded")
        res["failure"] = {fm: failure_eval(m, n_ep=60, mode=fm) for fm in f_modes}
    res["curve"] = dict(s1=h1.tolist(), s2=h2.tolist(), s3=h3.tolist())
    res["elapsed_s"] = time.time() - t0

    tag = os.path.basename(args.out).replace("run_", "").replace(".json", "")
    torch.save({k: v.detach().cpu() for k, v in m.state_dict().items()},
               f"results/model_{tag}.pt")
    print(f"[ckpt] results/model_{tag}.pt")
    if args.save_bundle:
        abstain_thr = None
        if "failure" in res and res["failure"]:
            first_f = next(iter(res["failure"].values()))
            abstain_thr = first_f.get("abstain_thr90")
        m_cfg = extract_model_config(m, env=args.env, cin=DOM.cin, obs=DOM.obs, u_max=DOM.U_MAX, n_do=DOM.N_DO)
        default_mode = "guarded_sigma_roll" if with_roll else ("cont_guarded" if args.cont_act > 0 else "guarded_sigma")
        p_cfg = PlanConfig(mode=default_mode, safety=SafetyConfig(abstain_threshold=abstain_thr))
        save_bundle(args.save_bundle, m, model_cfg=m_cfg, plan_cfg=p_cfg,
                    metadata={"seed": args.seed, "K": res["kappa"]["K"], "out": args.out})
        print(f"[bundle] {args.save_bundle}")
    with open(args.out, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"[done] {time.time()-t0:.1f}s -> {args.out}")


if __name__ == "__main__":
    import os
    os.makedirs("results", exist_ok=True)
    main()
