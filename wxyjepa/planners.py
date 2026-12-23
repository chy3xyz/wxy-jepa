"""无全局状态、线程安全的生产级规划器（不依赖 train.py 全局 DOM/DEV）。"""

from dataclasses import dataclass, field
import time
from typing import Any, Dict, Optional

import numpy as np
import torch

from . import env
from .config import PlanConfig
from .model import D, N_DO, WXYJEPA, do_onehot


@dataclass
class ActionResult:
    """单步推理结果对象：包含动作、三源不确定性、拒答标志与延迟。"""

    action: np.ndarray
    mode: str
    uncertainty: Dict[str, float] = field(default_factory=dict)
    abstain: bool = False
    reason: str = ""
    latency_ms: float = 0.0
    chosen_do: Optional[int] = None


class WXYPlanner:
    """显式依赖注入的规划器：支持多线程并发，支持全部主流单步/多步/连续/规范不变模式。"""

    def __init__(
        self,
        model: WXYJEPA,
        plan_cfg: Optional[PlanConfig] = None,
        *,
        u_max: float = 0.08,
        action_table: Optional[np.ndarray] = None,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.cfg = (plan_cfg or PlanConfig()).validate()
        self.u_max = float(u_max)
        self.a_dim = int(getattr(model, "a_dim", 2))
        self.device = device or next(model.parameters()).device
        if action_table is None:
            if self.a_dim == 2:
                scale = self.u_max / float(getattr(env, "U_MAX", 0.08))
                action_table = (np.stack([env.do_to_action(i) for i in range(N_DO)]) * scale).astype(np.float32)
            else:
                action_table = np.zeros((N_DO, self.a_dim), dtype=np.float32)
        self._action_table = torch.as_tensor(action_table, dtype=torch.float32, device=self.device)
        self._all_do_oh = do_onehot(torch.arange(N_DO, dtype=torch.long, device=self.device))

    @torch.no_grad()
    def _cem(self, s: torch.Tensor, s_g: torch.Tensor, alpha: torch.Tensor, dyn: str = "pred") -> torch.Tensor:
        h = self.cfg.cem_horizon
        pop = self.cfg.cem_pop
        mu = torch.zeros(h, self.a_dim, device=self.device)
        sig = torch.full((h, self.a_dim), 0.03, device=self.device)
        step_fn = self.model.roll.step if (dyn == "roll" and self.model.roll is not None) else self.model.pred
        for _ in range(self.cfg.cem_iters):
            U = (mu + sig * torch.randn(pop, h, self.a_dim, device=self.device)).clamp(-self.u_max, self.u_max)
            st = s.expand(pop, D).clone()
            for t in range(h):
                st = step_fn(st, U[:, t])
            cost = self.model.meaning.dist(st, s_g.expand_as(st), alpha.expand(pop, -1))
            idx = cost.argsort()[: self.cfg.cem_elite]
            mu = U[idx].mean(0)
            sig = (U[idx].std(0) + 0.01).clamp(max=0.05)
        return mu[0]

    @torch.no_grad()
    def _mppi(
        self,
        s: torch.Tensor,
        s_g: torch.Tensor,
        alpha: torch.Tensor,
        *,
        dyn: str = "pred",
        prev_a: Optional[torch.Tensor] = None,
        s_hist: Optional[torch.Tensor] = None,
        a_hist: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """多步动作序列 MPPI（支持任意 a_dim；可选 roll/temporal 推演、cont_act/proposal 热启动与 value_head 终端代价）。"""
        h = self.cfg.mppi_horizon
        pop = self.cfg.mppi_pop
        temp = max(float(self.cfg.mppi_temp), 1e-4)
        mu = torch.zeros(h, self.a_dim, device=self.device)
        if self.model.cont_act is not None and prev_a is not None:
            mu0, _ = self.model.cont_act(s, s_g - s, prev_a)
            mu = (mu0[0] * self.u_max).clamp(-self.u_max, self.u_max).unsqueeze(0).repeat(h, 1)
        elif self.model.proposal is not None and self.model.cont_act is None:
            mu0 = self.model.proposal.sample(s, s_g, n_samples=1, u_max=self.u_max)[0, 0]
            mu = mu0.clamp(-self.u_max, self.u_max).unsqueeze(0).repeat(h, 1)
        sig = torch.full((h, self.a_dim), self.u_max * 0.45, device=self.device)

        use_temporal = (
            dyn == "temporal"
            and self.model.temporal_pred is not None
            and s_hist is not None
            and a_hist is not None
            and s_hist.numel() > 0
            and a_hist.numel() > 0
        )
        if use_temporal:
            max_ctx = int(getattr(self.model.temporal_pred, "max_ctx", 8))
            s_h = s_hist.to(device=self.device, dtype=s.dtype)
            a_h = a_hist.to(device=self.device, dtype=s.dtype)
            if s_h.ndim == 2:
                s_h = s_h.unsqueeze(0)
            if a_h.ndim == 2:
                a_h = a_h.unsqueeze(0)
            t_hist = min(s_h.shape[1], a_h.shape[1], max(max_ctx - 1, 0))
            if t_hist > 0:
                s_base = s_h[:, -t_hist:, :].expand(pop, t_hist, D)
                a_base = a_h[:, -t_hist:, :].expand(pop, t_hist, self.a_dim)
            else:
                s_base = s.new_empty((pop, 0, D))
                a_base = s.new_empty((pop, 0, self.a_dim))
        else:
            step_fn = self.model.roll.step if (dyn == "roll" and self.model.roll is not None) else self.model.pred

        for _ in range(self.cfg.mppi_iters):
            eps = torch.randn(pop, h, self.a_dim, device=self.device) * sig
            U = (mu.unsqueeze(0) + eps).clamp(-self.u_max, self.u_max)
            st = s.expand(pop, D).clone()
            stage_cost = torch.zeros(pop, device=self.device)
            if use_temporal:
                s_ctx = torch.cat([s_base, s.unsqueeze(1).expand(pop, 1, D)], dim=1)
                a_ctx = a_base
                for t in range(h):
                    a_cur = U[:, t : t + 1, :]
                    a_win = torch.cat([a_ctx, a_cur], dim=1)[:, -max_ctx:, :]
                    s_win = s_ctx[:, -max_ctx:, :]
                    st = self.model.temporal_pred(s_win, a_win)
                    s_ctx = torch.cat([s_win, st.unsqueeze(1)], dim=1)[:, -max_ctx:, :]
                    keep_a = s_ctx.shape[1] - 1
                    a_ctx = a_win[:, -keep_a:, :] if keep_a > 0 else a_win[:, :0, :]
                    dt = self.model.meaning.dist(st, s_g.expand_as(st), alpha.expand(pop, -1))
                    w_t = 1.0 if t == h - 1 else (0.25 / max(h - 1, 1))
                    stage_cost = stage_cost + w_t * dt
            else:
                for t in range(h):
                    st = step_fn(st, U[:, t])
                    dt = self.model.meaning.dist(st, s_g.expand_as(st), alpha.expand(pop, -1))
                    w_t = 1.0 if t == h - 1 else (0.25 / max(h - 1, 1))
                    stage_cost = stage_cost + w_t * dt
            if self.model.value_head is not None:
                stage_cost = stage_cost + 0.5 * self.model.value_head(st, s_g.expand_as(st))
            c_min = stage_cost.min()
            weights = torch.softmax(-(stage_cost - c_min) / temp, dim=0)
            mu = (weights.view(pop, 1, 1) * U).sum(dim=0)
            sig = (sig * 0.75).clamp(min=self.u_max * 0.08)
        return mu[0]

    @torch.no_grad()
    def plan_step(
        self,
        obs: torch.Tensor,
        goal_obs: torch.Tensor,
        *,
        mode: Optional[str] = None,
        state: Optional[torch.Tensor] = None,
        goal: Optional[torch.Tensor] = None,
        prev_do: int = N_DO,
        prev_action: Optional[np.ndarray] = None,
        compute_uncertainty: bool = True,
        s_hist: Optional[torch.Tensor] = None,
        a_hist: Optional[torch.Tensor] = None,
    ) -> ActionResult:
        """执行单步闭环规划，返回 ActionResult。"""
        t0 = time.perf_counter()
        use_mode = mode or self.cfg.mode
        m = self.model
        dev = self.device

        o = obs.to(dev, dtype=torch.float32)
        if o.ndim == 3:
            o = o.unsqueeze(0)
        og = goal_obs.to(dev, dtype=torch.float32)
        if og.ndim == 3:
            og = og.unsqueeze(0)

        s = m.enc(o)
        s_g = m.enc_t(og)
        st_t = (
            torch.zeros(1, 4, device=dev)
            if state is None
            else torch.as_tensor(state, dtype=torch.float32, device=dev).view(1, 4)
        )
        gl_t = (
            torch.zeros(1, 2, device=dev)
            if goal is None
            else torch.as_tensor(goal, dtype=torch.float32, device=dev).view(1, 2)
        )
        gf = m.goal_feat(st_t, gl_t, latent=s, goal_latent=s_g)
        alpha = m.meaning.alpha(s, gf)

        prev_t = torch.full((1,), int(prev_do), dtype=torch.long, device=dev)
        if prev_action is None:
            prev_a = torch.zeros(1, self.a_dim, device=dev)
        else:
            prev_a = (torch.as_tensor(prev_action, dtype=torch.float32, device=dev).view(1, self.a_dim) / self.u_max).clamp(-1.0, 1.0)

        chosen_do: Optional[int] = None
        cand_A: Optional[torch.Tensor] = None
        cand_do: Optional[torch.Tensor] = None

        if use_mode == "wxy":
            u = self._cem(s, s_g, alpha, dyn="pred")
            cand_A = u.view(1, self.a_dim)
        elif use_mode in ("mppi", "mppi_roll", "mppi_temporal"):
            if use_mode == "mppi_roll":
                dyn = "roll"
            elif (
                use_mode == "mppi_temporal"
                and m.temporal_pred is not None
                and s_hist is not None
                and a_hist is not None
                and s_hist.numel() > 0
                and a_hist.numel() > 0
            ):
                dyn = "temporal"
            else:
                dyn = "pred"
            u = self._mppi(
                s,
                s_g,
                alpha,
                dyn=dyn,
                prev_a=prev_a,
                s_hist=s_hist,
                a_hist=a_hist,
            )
            cand_A = u.view(1, self.a_dim)
        elif use_mode in ("greedy_wxy", "greedy_form_gauge"):
            cand_A = self._action_table
            cand_do = torch.arange(N_DO, dtype=torch.long, device=dev)
            p = m.pred(s.expand(N_DO, -1), cand_A)
            if use_mode == "greedy_form_gauge":
                c = m.fsq.dist_form_gauge(m.fsq.quantize(p), m.fsq.quantize(s_g).expand(N_DO, -1))
            else:
                c = m.meaning.dist(p, s_g.expand(N_DO, -1), alpha.expand(N_DO, -1))
            chosen_do = int(c.argmin())
            u = cand_A[chosen_do]
        elif use_mode in ("guarded_sigma", "guarded_sigma_roll", "cont_sigma"):
            z0 = m.fsq.quantize(s)
            s_lift = m.lift(m.sigma(z0.expand(N_DO, -1), self._all_do_oh))
            c_sig = m.meaning.dist(s_lift, s_g.expand(N_DO, -1), alpha.expand(N_DO, -1))
            if use_mode == "cont_sigma":
                top4 = c_sig.argsort()[:4]
                base_A = self._action_table[top4]
                cands = [base_A]
                for ang in (-0.11, 0.11):
                    ca, sa = float(np.cos(ang)), float(np.sin(ang))
                    rot = torch.stack(
                        [base_A[:, 0] * ca - base_A[:, 1] * sa, base_A[:, 0] * sa + base_A[:, 1] * ca],
                        dim=-1,
                    )
                    cands.append(rot.clamp(-self.u_max, self.u_max))
                cands.append((base_A * 0.75).clamp(-self.u_max, self.u_max))
                cand_A = torch.cat(cands, dim=0)
                p = m.pred(s.expand(len(cand_A), -1), cand_A)
                c = m.meaning.dist(p, s_g.expand(len(cand_A), -1), alpha.expand(len(cand_A), -1))
                u = cand_A[int(c.argmin())]
            else:
                k = min(self.cfg.top_k, N_DO)
                top = c_sig.argsort()[:k]
                cand_do = top
                cand_A = self._action_table[top]
                if use_mode == "guarded_sigma_roll" and m.roll is not None:
                    rep = cand_A.unsqueeze(1).repeat(1, m.roll.k, 1)
                    p = m.roll(s.expand(k, -1), rep)
                else:
                    p = m.pred(s.expand(k, -1), cand_A)
                c = m.meaning.dist(p, s_g.expand(k, -1), alpha.expand(k, -1))
                idx = int(c.argmin())
                chosen_do = int(top[idx])
                u = cand_A[idx]
        elif use_mode == "guarded_form_gauge":
            z0 = m.fsq.quantize(s)
            zg = m.fsq.quantize(s_g)
            z_next = m.sigma(z0.expand(N_DO, -1), self._all_do_oh)
            c_fg = m.fsq.dist_form_gauge(z_next, zg.expand(N_DO, -1))
            k = min(self.cfg.top_k, N_DO)
            top = c_fg.argsort()[:k]
            cand_do = top
            cand_A = self._action_table[top]
            p = m.pred(s.expand(k, -1), cand_A)
            c = m.meaning.dist(p, s_g.expand(k, -1), alpha.expand(k, -1))
            idx = int(c.argmin())
            chosen_do = int(top[idx])
            u = cand_A[idx]
        elif use_mode in ("direct", "guarded", "guarded_roll", "guarded_hybrid"):
            if m.intent is None:
                raise ValueError(f"模式 {use_mode!r} 需要模型启用 with_intent=True")
            logits = m.intent(s, s_g - s, prev_t)
            if use_mode == "direct":
                chosen_do = int(logits.argmax(-1)[0])
                u = self._action_table[chosen_do]
                cand_A = u.view(1, 2)
                cand_do = torch.tensor([chosen_do], dtype=torch.long, device=dev)
            else:
                k = min(self.cfg.top_k, N_DO)
                if use_mode == "guarded_hybrid":
                    top_i = logits[0].topk(4).indices
                    z0 = m.fsq.quantize(s)
                    s_lift = m.lift(m.sigma(z0.expand(N_DO, -1), self._all_do_oh))
                    top_s = m.meaning.dist(s_lift, s_g.expand(N_DO, -1), alpha.expand(N_DO, -1)).argsort()[:4]
                    top = torch.unique(torch.cat([top_i, top_s], dim=0))
                else:
                    top = logits[0].topk(k).indices
                cand_do = top
                cand_A = self._action_table[top]
                if use_mode == "guarded_roll" and m.roll is not None:
                    rep = cand_A.unsqueeze(1).repeat(1, m.roll.k, 1)
                    p = m.roll(s.expand(len(top), -1), rep)
                else:
                    p = m.pred(s.expand(len(top), -1), cand_A)
                c = m.meaning.dist(p, s_g.expand(len(top), -1), alpha.expand(len(top), -1))
                idx = int(c.argmin())
                chosen_do = int(top[idx])
                u = cand_A[idx]
        elif use_mode in ("cont_direct", "cont_guarded", "cont_guarded_roll"):
            if m.cont_act is None:
                raise ValueError(f"模式 {use_mode!r} 需要模型启用 with_cont_act=True")
            if use_mode == "cont_direct":
                mu_ca, _ = m.cont_act(s, s_g - s, prev_a)
                u = (mu_ca[0] * self.u_max).clamp(-self.u_max, self.u_max)
                cand_A = u.view(1, self.a_dim)
            else:
                cand_A = m.cont_act.sample_candidates(s, s_g - s, prev_a, k=self.cfg.top_k, u_max=self.u_max)
                if use_mode == "cont_guarded_roll" and m.roll is not None:
                    rep = cand_A.unsqueeze(1).repeat(1, m.roll.k, 1)
                    p = m.roll(s.expand(len(cand_A), -1), rep)
                else:
                    p = m.pred(s.expand(len(cand_A), -1), cand_A)
                c = m.meaning.dist(p, s_g.expand(len(cand_A), -1), alpha.expand(len(cand_A), -1))
                u = cand_A[int(c.argmin())]
        elif use_mode == "quasimetric":
            if m.quasimetric is None:
                raise ValueError("模式 'quasimetric' 需要模型启用 with_quasimetric=True")
            cand_A = self._action_table if self.a_dim == 2 else (
                torch.randn(max(16, self.cfg.top_k * 2), self.a_dim, device=dev) * (self.u_max * 0.5)
            ).clamp(-self.u_max, self.u_max)
            p = m.pred(s.expand(len(cand_A), -1), cand_A)
            c = m.quasimetric.dist(p, s_g.expand(len(cand_A), -1))
            if m.value_head is not None:
                c = c + 0.5 * m.value_head(p, s_g.expand(len(cand_A), -1))
            idx = int(c.argmin())
            u = cand_A[idx]
        elif use_mode == "proposal_guarded":
            if m.proposal is None:
                raise ValueError("模式 'proposal_guarded' 需要模型启用 proposal_head='gmm' 或 'flow'")
            k = max(self.cfg.top_k, 8)
            cand_A = m.proposal.sample(s, s_g, n_samples=k, u_max=self.u_max)[0]
            p = m.pred(s.expand(len(cand_A), -1), cand_A)
            if m.quasimetric is not None:
                c = m.quasimetric.dist(p, s_g.expand(len(cand_A), -1))
            else:
                c = m.meaning.dist(p, s_g.expand(len(cand_A), -1), alpha.expand(len(cand_A), -1))
            if m.value_head is not None:
                c = c + 0.5 * m.value_head(p, s_g.expand(len(cand_A), -1))
            u = cand_A[int(c.argmin())]
        else:
            raise ValueError(f"WXYPlanner 暂不支持模式: {use_mode!r}")

        unc: Dict[str, float] = {}
        if compute_uncertainty and cand_A is not None:
            unc = m.assess_uncertainty(o, s, s_g, alpha, cand_A, do_idx=cand_do, og=og)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ActionResult(
            action=u.detach().cpu().numpy().astype(np.float32),
            mode=use_mode,
            uncertainty=unc,
            abstain=False,
            reason="",
            latency_ms=elapsed_ms,
            chosen_do=chosen_do,
        )
