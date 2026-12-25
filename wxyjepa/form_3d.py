"""3D 连续动作象层（FSQ 阶段符号转移 + 卡死监控）与多步潜空间 MPC（基于 CausalTemporalPredictor）。"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from .model import D, FSQ, Lift, WXYJEPA, ZD
from .proposals import TemporalFlowActionHead, filter_in_manifold
from .temporal import CausalTemporalPredictor


def extract_aloha_contact_phases(states: np.ndarray, rem_steps: np.ndarray) -> np.ndarray:
    """零特权自监督提取 ALOHA 14-DoF 5 个物理接触阶段标签（仅用双臂夹爪本体与轨迹进度）。

    阶段定义：
      0: Approach   (右夹爪张开，早期接近红方块)
      1: Grasp      (右夹爪刚闭合，抓取红方块)
      2: Lift/Move  (右夹爪紧闭、左夹爪张开，抬起并移向空中交接区)
      3: Handoff    (左右双夹爪同时闭合，空中交接)
      4: Transfer   (右夹爪松开、左夹爪紧闭，完成传递与撤离)
    """
    n = len(states)
    g_right = states[:, 6]
    g_left = states[:, 13]
    r_mid = 0.5 * (float(g_right.min()) + float(g_right.max()))
    l_mid = 0.5 * (float(g_left.min()) + float(g_left.max()))
    # ALOHA 仿真中夹爪值越小越闭合，较大为张开
    r_closed = g_right < r_mid
    l_closed = g_left < l_mid
    progress = 1.0 - rem_steps

    phases = np.zeros(n, dtype=np.int64)
    # 先标记后期阶段，再覆盖早期
    phases[r_closed & (~l_closed) & (progress < 0.45)] = 1
    phases[r_closed & (~l_closed) & (progress >= 0.45)] = 2
    phases[r_closed & l_closed] = 3
    phases[(~r_closed) & l_closed & (progress > 0.35)] = 4
    # 若后期双夹爪短暂都张开，归入阶段 4（释放收尾）
    phases[(~r_closed) & (~l_closed) & (progress > 0.80)] = 4
    return phases


class ContinuousFormLayer(nn.Module):
    """面向高维连续动作的 3D 象层：FSQ 商码 + 连续动作符号转移 Σ(z, a) + Lift + 阶段头 + 卡死监控。"""

    def __init__(
        self,
        z_dim: int = D,
        a_dim: int = 14,
        zd: int = ZD,
        levels: int = 16,
        n_phases: int = 5,
        hidden: int = 256,
    ) -> None:
        super().__init__()
        self.z_dim = int(z_dim)
        self.a_dim = int(a_dim)
        self.zd = int(zd)
        self.n_phases = int(n_phases)

        self.fsq = FSQ(d=self.z_dim, zd=self.zd, levels=levels)
        self.lift = Lift(zd=self.zd, d=self.z_dim)
        self.sigma_cont = nn.Sequential(
            nn.Linear(self.zd + self.a_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.zd),
        )
        self.phase_head = nn.Sequential(
            nn.Linear(self.zd, 64),
            nn.SiLU(),
            nn.Linear(64, self.n_phases),
        )
        self.register_buffer("phase_values", torch.arange(self.n_phases, dtype=torch.float32), persistent=False)

    def encode_form(self, s: Tensor) -> Tuple[Tensor, Tensor]:
        """将物层潜状态 s 量化为象层离散商码 (z_st, z_hard)。"""
        return self.fsq(s)

    def predict_next_form(self, z: Tensor, a: Tensor) -> Tensor:
        """连续动作象层转移 Σ(z_t, a_t) -> ẑ_{t+1}（残差形式）。"""
        return z + 0.5 * self.sigma_cont(torch.cat([z, a], dim=-1))

    def phase_logits(self, z: Tensor) -> Tensor:
        return self.phase_head(z)

    def expected_phase(self, z: Tensor) -> Tensor:
        """返回连续期望阶段进度 φ ∈ [0, n_phases - 1]。"""
        probs = F.softmax(self.phase_head(z), dim=-1)
        return (probs * self.phase_values.to(device=z.device, dtype=z.dtype)).sum(dim=-1)

    def commutator_error(self, s_pred: Tensor, z_next_pred: Tensor) -> Tensor:
        """象-物对易子残差 ||ŝ_{t+1} - Lift(Σ(z_t, a_t))|| / (||ŝ_{t+1}|| + 1e-6)。"""
        s_lift = self.lift(z_next_pred)
        return (s_pred - s_lift).norm(dim=-1) / (s_pred.norm(dim=-1) + 1e-6)

    def loss(
        self,
        s: Tensor,
        a: Tensor,
        s_next: Tensor,
        phase: Tensor,
        phase_next: Tensor,
        a_neg: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Dict[str, float]]:
        """联合训练 FSQ 商码、Lift、连续符号转移 Σ 与 5 阶段接触头。"""
        z_st, z_hard = self.fsq(s)
        with torch.no_grad():
            z_next_target = self.fsq.quantize(s_next)
        if self.training:
            self.fsq.update_form_stats(z_hard.detach(), momentum=0.96)

        l_lift = F.mse_loss(self.lift(z_st), s.detach())
        z_next_pred = self.predict_next_form(z_st, a)
        l_sigma = F.mse_loss(z_next_pred, z_next_target)
        l_comm = F.mse_loss(self.lift(z_next_pred), s_next.detach())

        logits_cur = self.phase_head(z_st)
        logits_nxt = self.phase_head(z_next_pred)
        l_phase = F.cross_entropy(logits_cur, phase) + 0.8 * F.cross_entropy(logits_nxt, phase_next)

        if a_neg is not None:
            z_neg = self.predict_next_form(z_st.detach(), a_neg)
            err_pos = (z_next_pred.detach() - z_next_target).pow(2).mean(dim=-1)
            err_neg = (z_neg - z_next_target).pow(2).mean(dim=-1)
            l_cf = F.relu(err_pos - err_neg + 0.05).mean()
        else:
            l_cf = s.new_tensor(0.0)

        total = l_lift + 1.5 * l_sigma + 0.5 * l_comm + 0.5 * l_phase + 0.3 * l_cf
        with torch.no_grad():
            acc = float((logits_cur.argmax(dim=-1) == phase).float().mean().item())
        metrics = {
            "loss": float(total.detach().item()),
            "lift": float(l_lift.detach().item()),
            "sigma": float(l_sigma.detach().item()),
            "comm": float(l_comm.detach().item()),
            "phase_acc": acc,
        }
        return total, metrics


def _znorm_safe(x: Tensor, min_std: float = 0.05) -> Tensor:
    std = x.std(unbiased=False).clamp_min(min_std)
    return (x - x.mean()) / std


class MultiStepLatentMPC:
    """物-象-义三源协同多步潜空间 MPC（支持 H=1/2/3 个 chunk 前瞻 + 象层卡死检测破僵）。"""

    def __init__(
        self,
        model: WXYJEPA,
        flow_head: TemporalFlowActionHead,
        form_layer: Optional[ContinuousFormLayer] = None,
        temporal_pred: Optional[CausalTemporalPredictor] = None,
        *,
        chunk: int = 48,
        act_dim: int = 14,
        horizon: int = 2,
        gamma: float = 0.85,
        stall_eps: float = 0.45,
        stall_patience: int = 2,
    ) -> None:
        self.model = model
        self.flow_head = flow_head
        self.form_layer = form_layer
        self.temporal_pred = temporal_pred
        self.chunk = int(chunk)
        self.act_dim = int(act_dim)
        self.horizon = int(horizon)
        self.gamma = float(gamma)
        self.stall_eps = float(stall_eps)
        self.stall_patience = int(stall_patience)

        self._s_hist: List[Tensor] = []
        self._a_hist: List[Tensor] = []
        self._z_prev: Optional[Tensor] = None
        self._stall_count: int = 0
        self.stall_triggers: int = 0

    def reset(self) -> None:
        self._s_hist.clear()
        self._a_hist.clear()
        self._z_prev = None
        self._stall_count = 0

    @torch.no_grad()
    def _detect_stall(self, s: Tensor) -> Tuple[bool, Optional[Tensor]]:
        if self.form_layer is None:
            return False, None
        z_cur = self.form_layer.fsq.quantize(s)  # (1, zd)
        is_stalled = False
        if self._z_prev is not None:
            dz = float(self.form_layer.fsq.dist_form_gauge(z_cur, self._z_prev).item())
            if dz < self.stall_eps:
                self._stall_count += 1
            else:
                self._stall_count = 0
            if self._stall_count >= self.stall_patience:
                is_stalled = True
                self.stall_triggers += 1
        self._z_prev = z_cur.clone()
        return is_stalled, z_cur

    @torch.no_grad()
    def select_action(
        self,
        s: Tensor,
        s_g: Tensor,
        alpha: Tensor,
        *,
        prev_tail: Optional[Tensor] = None,
        exec_steps: int = 24,
        n_samples: int = 16,
        keep_k: int = 8,
        noise_scale: float = 0.20,
        use_form: bool = True,
        horizon: Optional[int] = None,
    ) -> Tensor:
        """在流形内候选集上执行 H-chunk 三源多步潜空间 MPC，返回最优动作块 (chunk * act_dim,)。"""
        h_steps = self.horizon if horizon is None else int(horizon)
        raw = self.flow_head.sample(
            s, s_g, n_samples=n_samples, n_steps=5, u_max=1.0, solver="heun", noise_scale=noise_scale
        )[0]
        cands = filter_in_manifold(raw, keep_k=keep_k, knn=min(4, max(1, keep_k // 2)))
        k = cands.shape[0]

        is_stalled, z_cur = self._detect_stall(s) if (use_form and self.form_layer is not None) else (False, None)

        s_exp = s.expand(k, -1)
        sg_exp = s_g.expand(k, -1)
        al_exp = alpha.expand(k, -1)

        # 第 1 步：3-member 集成预测提供认知不确定性 + 多步因果预测器（若可用）提供时序一致预测
        ens_p = self.model.predict_ensemble(s_exp, cands)  # (M, K, D)
        m_cnt = ens_p.shape[0]
        v_all = torch.stack([self.model.value_head(ens_p[i], sg_exp) for i in range(m_cnt)], dim=0)
        d_all = torch.stack([self.model.meaning.dist(ens_p[i], sg_exp, al_exp) for i in range(m_cnt)], dim=0)
        c_q = self.model.quasimetric.dist(ens_p[0], sg_exp)

        v_mean, d_mean = v_all.mean(dim=0), d_all.mean(dim=0)
        u_pen = (
            _znorm_safe(v_all.std(dim=0, unbiased=False), 0.02)
            + 0.5 * _znorm_safe(ens_p.std(dim=0, unbiased=False).norm(dim=-1), 0.02)
            if m_cnt > 1
            else torch.zeros_like(v_mean)
        )
        score = (
            0.65 * _znorm_safe(v_mean, 0.05)
            + 0.25 * _znorm_safe(d_mean, 0.05)
            + 0.10 * _znorm_safe(c_q, 0.05)
            + 0.30 * u_pen
        )

        # 象层 1-step 评分：对易子一致性 + 阶段推进 + 卡死破僵
        if use_form and self.form_layer is not None and z_cur is not None:
            z_exp = z_cur.expand(k, -1)
            z_nxt = self.form_layer.predict_next_form(z_exp, cands)
            u_form = self.form_layer.commutator_error(ens_p[0], z_nxt)
            phi_cur = self.form_layer.expected_phase(z_exp)
            phi_nxt = self.form_layer.expected_phase(z_nxt)
            d_phi = phi_nxt - phi_cur
            score = score + 0.15 * _znorm_safe(u_form, 0.02) - 0.18 * _znorm_safe(d_phi, 0.05)
            if is_stalled:
                # 检测到符号停滞（悬停/空抓）：奖励能跳出当前 FSQ 商等价类的候选
                form_escape = self.form_layer.fsq.dist_form_gauge(z_nxt, z_exp)
                score = score - 0.35 * _znorm_safe(form_escape, 0.05) - 0.20 * _znorm_safe(d_phi, 0.05)

        # 多步潜空间前瞻 (h = 2 .. h_steps)：使用 CausalTemporalPredictor 滚动展开
        if h_steps > 1 and self.temporal_pred is not None:
            max_ctx = self.temporal_pred.max_ctx
            # 构建历史滑窗 s_win: (K, T, D), a_past: (K, T-1, A)
            hist_s = (self._s_hist + [s])[-(max_ctx):]
            s_win = torch.cat(hist_s, dim=0).unsqueeze(0).expand(k, -1, -1)  # (K, T, D)
            n_past_a = s_win.shape[1] - 1
            if n_past_a > 0 and len(self._a_hist) >= n_past_a:
                a_past = torch.cat(self._a_hist[-n_past_a:], dim=0).unsqueeze(0).expand(k, -1, -1)
                a_win = torch.cat([a_past, cands.unsqueeze(1)], dim=1)
            else:
                s_win = s_exp.unsqueeze(1)
                a_win = cands.unsqueeze(1)

            s_step = self.temporal_pred(s_win, a_win)  # (K, D)
            z_step = self.form_layer.fsq.quantize(s_step) if (use_form and self.form_layer is not None) else None

            for h in range(1, h_steps):
                w_h = self.gamma ** h
                # 从想象状态 s_step 确定性续接下一 chunk（3-step Heun，极快）
                a_next = self.flow_head.sample(
                    s_step, sg_exp, n_samples=1, n_steps=3, u_max=1.0, solver="heun", noise_scale=0.0
                )[:, 0, :]
                s_win = torch.cat([s_win, s_step.unsqueeze(1)], dim=1)[:, -max_ctx:, :]
                a_win = torch.cat([a_win, a_next.unsqueeze(1)], dim=1)[:, -max_ctx:, :]
                s_next = self.temporal_pred(s_win, a_win)

                v_h = self.model.value_head(s_next, sg_exp)
                d_h = self.model.meaning.dist(s_next, sg_exp, al_exp)
                q_h = self.model.quasimetric.dist(s_next, sg_exp)
                step_cost = 0.65 * _znorm_safe(v_h, 0.05) + 0.25 * _znorm_safe(d_h, 0.05) + 0.10 * _znorm_safe(q_h, 0.05)

                if use_form and self.form_layer is not None and z_step is not None:
                    z_nxt_h = self.form_layer.predict_next_form(z_step, a_next)
                    u_f_h = self.form_layer.commutator_error(s_next, z_nxt_h)
                    d_phi_h = self.form_layer.expected_phase(z_nxt_h) - self.form_layer.expected_phase(z_step)
                    step_cost = step_cost + 0.15 * _znorm_safe(u_f_h, 0.02) - 0.18 * _znorm_safe(d_phi_h, 0.05)
                    z_step = self.form_layer.fsq.quantize(s_next)

                score = score + w_h * 0.50 * step_cost
                s_step = s_next

        if prev_tail is not None and exec_steps < self.chunk:
            overlap = self.chunk - exec_steps
            cur_head = cands.view(k, self.chunk, self.act_dim)[:, :overlap]
            cont_dist = (cur_head - prev_tail.unsqueeze(0)).pow(2).mean(dim=(1, 2)).sqrt()
            score = score + 0.08 * _znorm_safe(cont_dist, 0.05)

        best_i = int(score.argmin())
        chosen = cands[best_i]

        # 更新在线因果历史滑窗
        self._s_hist.append(s.detach().clone())
        self._a_hist.append(chosen.detach().unsqueeze(0).clone())
        if self.temporal_pred is not None:
            max_keep = self.temporal_pred.max_ctx
            if len(self._s_hist) > max_keep:
                self._s_hist = self._s_hist[-max_keep:]
                self._a_hist = self._a_hist[-max_keep:]
        return chosen
