"""模块化、零全局状态的生产级训练器（支持断点续训 Resume、NaN 熔断、验证集最优权重与 Bundle 导出）。"""

import copy
from dataclasses import dataclass, field
import os
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .bundle import build_model_from_config, extract_model_config, save_bundle
from .config import ModelConfig, PlanConfig, SafetyConfig
from .data import EpisodeBuffer
from .model import WXYJEPA, do_onehot, vicreg
from .temporal import sigreg_isotropic_loss, vicreg_loss


@dataclass
class TrainCheckpoint:
    """训练断点元数据，用于精确恢复 stage / step / best_val_loss。"""

    stage: str = "s1"
    step: int = 0
    best_val_loss: float = float("inf")
    skipped_nan_steps: int = 0
    history: Dict[str, List[float]] = field(default_factory=lambda: {"s1": [], "s2": [], "s3": [], "s4": []})


class WXYTrainer:
    """无全局状态（不依赖 train.py DOM/DEV）的模块化四阶段训练器。"""

    def __init__(
        self,
        model_cfg: ModelConfig,
        *,
        device: str = "cpu",
        lr: float = 1e-3,
        grad_clip: float = 1.0,
        seed: int = 0,
    ):
        self.model_cfg = model_cfg.validate()
        self.device = torch.device(device)
        self.lr = float(lr)
        self.grad_clip = float(grad_clip)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.model: WXYJEPA = build_model_from_config(self.model_cfg).to(self.device)
        self.state = TrainCheckpoint()
        self._best_state_dict: Optional[Dict[str, torch.Tensor]] = None

    def _safe_step(self, opt: torch.optim.Optimizer, loss: torch.Tensor, params: List[torch.nn.Parameter]) -> bool:
        """带 NaN/Inf 熔断与梯度裁剪的安全反向传播步。返回是否成功更新。"""
        if not torch.isfinite(loss):
            self.state.skipped_nan_steps += 1
            opt.zero_grad(set_to_none=True)
            return False
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if self.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, self.grad_clip)
        for p in params:
            if p.grad is not None and not torch.isfinite(p.grad).all():
                self.state.skipped_nan_steps += 1
                opt.zero_grad(set_to_none=True)
                return False
        opt.step()
        return True

    @torch.no_grad()
    def eval_val_loss(self, val_buf: EpisodeBuffer, bs: int = 64, *, dec_w: float = 0.5) -> float:
        """在独立验证集上计算无泄漏物层预测 + 重建综合损失。"""
        self.model.eval()
        b = val_buf.batch(bs, self.rng, self.device)
        s = self.model.enc(b["o"])
        s2 = self.model.enc_t(b["o2"])
        p = self.model.pred(s, b["a"])
        total = F.mse_loss(p, s2)
        if dec_w > 0:
            total = total + dec_w * F.mse_loss(self.model.dec(s), b["o"])
        self.model.train()
        return float(total.item())

    def fit_stage1(
        self,
        train_buf: EpisodeBuffer,
        *,
        steps: int = 100,
        bs: int = 64,
        val_buf: Optional[EpisodeBuffer] = None,
        eval_every: int = 50,
        ckpt_path: Optional[str] = None,
        dec_w: float = 0.5,
        vicreg_w: float = 0.0,
        sigreg_w: float = 0.0,
        slow_feat_w: float = 0.0,
        causal_self: Optional[bool] = None,
    ) -> List[float]:
        """S1 物层训练，支持从断点继续、验证集最优权重保存、--causal_self 与 NaN 熔断。"""
        m = self.model
        m.train()
        use_cs = bool(self.model_cfg.with_causal_self if causal_self is None else causal_self)
        has_act_idm = getattr(m, "act_idm", None) is not None
        params = list(m.enc.parameters()) + list(m.pred.parameters())
        if dec_w > 0:
            params += list(m.dec.parameters())
        if use_cs and has_act_idm:
            params += list(m.act_idm.parameters())
        if not self.model_cfg.no_priv_state:
            params += list(m.readout.parameters())
        if m.cont_act is not None:
            params += list(m.cont_act.parameters())
        opt = torch.optim.Adam(params, lr=self.lr)
        start_step = self.state.step if self.state.stage == "s1" else 0
        self.state.stage = "s1"

        for it in range(start_step, steps):
            b = train_buf.batch(bs, self.rng, self.device)
            s = m.enc(b["o"])
            s2 = m.enc_t(b["o2"]).detach()
            p = m.pred(s, b["a"])
            l_pred = F.mse_loss(p, s2)
            l_v = vicreg(s)
            loss = l_pred + 0.5 * l_v
            if dec_w > 0:
                if use_cs:
                    w_pix = 1.0 + 10.0 * (b["o"] > 0.05).float() + 20.0 * (b["o2"] - b["o"]).abs()
                    l_rec = ((m.dec(s) - b["o"]).pow(2) * w_pix).mean()
                else:
                    l_rec = F.mse_loss(m.dec(s), b["o"])
                loss = loss + dec_w * l_rec
            s2_on = m.enc(b["o2"]) if ((use_cs and has_act_idm) or slow_feat_w > 0) else None
            if use_cs:
                if has_act_idm and s2_on is not None:
                    l_aidm = F.mse_loss(m.act_idm(torch.cat([s, s2_on], -1)), b["a"] / self.model_cfg.u_max)
                    loss = loss + 0.5 * l_aidm
                perm_cf = torch.randperm(s.shape[0], device=s.device)
                p_neg = m.pred(s.detach(), b["a"][perm_cf])
                d_pos = (p - s2).pow(2).mean(dim=1)
                d_neg = (p_neg - s2).pow(2).mean(dim=1)
                loss = loss + 0.5 * F.relu(d_pos - d_neg + 0.08).mean()
            if vicreg_w > 0:
                loss = loss + vicreg_w * vicreg_loss(s, s2)[0]
            if sigreg_w > 0:
                loss = loss + sigreg_w * sigreg_isotropic_loss(s)[0]
            if slow_feat_w > 0 and s2_on is not None:
                d_adj = (s2_on - s).norm(dim=-1)
                perm = torch.randperm(s.shape[0], device=s.device)
                d_far = (s[perm].detach() - s).norm(dim=-1)
                l_slow = 0.25 * d_adj.pow(2).mean() + F.relu(d_adj - d_far + 0.5).mean()
                loss = loss + slow_feat_w * l_slow
            if not self.model_cfg.no_priv_state:
                loss = loss + 0.5 * F.mse_loss(m.readout(s), b["s"])
            if m.cont_act is not None:
                s_g = m.enc_t(b["og"]).detach()
                loss = loss + 0.05 * m.cont_act.nll(s, s_g - s, b["prev_a"] / self.model_cfg.u_max, b["a"] / self.model_cfg.u_max)

            if self._safe_step(opt, loss, params):
                m.ema_update(0.995)
                self.state.history["s1"].append(float(loss.item()))
            self.state.step = it + 1

            if val_buf is not None and ((it + 1) % eval_every == 0 or it + 1 == steps):
                v_loss = self.eval_val_loss(val_buf, bs=min(bs, val_buf.n), dec_w=dec_w)
                if v_loss < self.state.best_val_loss:
                    self.state.best_val_loss = v_loss
                    self._best_state_dict = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                if ckpt_path is not None:
                    self.save_train_state(ckpt_path, opt=opt)

        if self._best_state_dict is not None:
            m.load_state_dict({k: v.to(self.device) for k, v in self._best_state_dict.items()})
        return self.state.history["s1"]

    def fit_stage2(self, train_buf: EpisodeBuffer, *, steps: int = 80, bs: int = 64) -> List[float]:
        """S2 象层接地训练，若启用 `temporal_pred` 则联合训练多帧因果时序预测器。"""
        m = self.model
        m.train()
        s2_params = (
            list(m.fsq.parameters())
            + list(m.sigma.parameters())
            + list(m.lift.parameters())
            + list(m.idm.parameters())
        )
        if m.temporal_pred is not None:
            s2_params += list(m.temporal_pred.parameters())
        opt2 = torch.optim.Adam(s2_params, lr=self.lr)
        self.state.stage = "s2"
        for it in range(steps):
            b = train_buf.batch(bs, self.rng, self.device)
            with torch.no_grad():
                s = m.enc(b["o"])
                s2 = m.enc_t(b["o2"])
                p = m.pred(s, b["a"])
            z, _ = m.fsq(s)
            m.fsq.update_form_stats(z)
            d1h = do_onehot(b["do"])
            loss = (
                F.mse_loss(m.sigma(z, d1h), m.fsq.quantize(s2))
                + F.mse_loss(m.lift(z), s)
                + F.mse_loss(m.lift(m.sigma(z, d1h)), p)
            )
            if m.temporal_pred is not None:
                seq_len = min(4, m.temporal_pred.max_ctx)
                b_seq = train_buf.batch_seq(bs, seq_len, self.rng, self.device)
                o_seq = b_seq["o"]
                o2_seq = b_seq["o2"]
                a_seq = b_seq["a"]
                b_sz, t_len = o_seq.shape[:2]
                with torch.no_grad():
                    s_seq = m.enc(o_seq.reshape(b_sz * t_len, *o_seq.shape[2:])).view(b_sz, t_len, -1)
                    s_next_seq = m.enc_t(o2_seq.reshape(b_sz * t_len, *o2_seq.shape[2:])).view(b_sz, t_len, -1)
                loss = loss + F.mse_loss(m.temporal_pred(s_seq, a_seq), s_next_seq[:, -1])
            if self._safe_step(opt2, loss, s2_params):
                self.state.history["s2"].append(float(loss.item()))
            self.state.step = it + 1
        return self.state.history["s2"]

    def fit_stage3(
        self,
        train_buf: EpisodeBuffer,
        *,
        steps: int = 60,
        bs: int = 64,
        causal_self: Optional[bool] = None,
    ) -> List[float]:
        """S3 义层对齐训练，支持 causal_self 单步标量进展对齐以及 quasimetric / value_head / proposal。"""
        m = self.model
        m.train()
        use_cs = bool(self.model_cfg.with_causal_self if causal_self is None else causal_self)
        s3_params = list(m.meaning.parameters())
        if self.model_cfg.no_priv_state:
            s3_params += list(m.goal_proj.parameters())
        if m.quasimetric is not None:
            s3_params += list(m.quasimetric.parameters())
        if m.value_head is not None:
            s3_params += list(m.value_head.parameters())
        if m.proposal is not None:
            s3_params += list(m.proposal.parameters())

        value_target = None
        if m.value_head is not None:
            value_target = copy.deepcopy(m.value_head).to(self.device)
            for p_t in value_target.parameters():
                p_t.requires_grad_(False)

        opt3 = torch.optim.Adam(s3_params, lr=self.lr)
        self.state.stage = "s3"
        for it in range(steps):
            b = train_buf.batch(bs, self.rng, self.device)
            with torch.no_grad():
                s = m.enc(b["o"])
                s_g = m.enc_t(b["og"])
                s2 = m.enc_t(b["o2"]) if (use_cs or m.quasimetric is not None or m.value_head is not None) else None
                p = m.pred(s, b["a"]) if use_cs else None
            m.meaning.update_stats(s)
            gf = m.goal_feat(b["s"], b["goal"], latent=s, goal_latent=s_g)
            alpha = m.meaning.alpha(s, gf)
            d_g = m.meaning.dist(s, s_g, alpha)
            d_task = torch.norm(b["s"][:, 2:4] - b["goal"], dim=1)
            l_metric = (d_g / (d_g.mean().detach() + 1e-6) - d_task / (d_task.mean().detach() + 1e-6)).abs().mean()
            if use_cs and p is not None:
                d_g2 = m.meaning.dist(p, s_g, alpha)
                d_task2 = torch.norm(b["s2"][:, 2:4] - b["goal"], dim=1)
                dg_step = (d_g2 - d_g) / (d_g.mean().detach() + 1e-6)
                dt_step = (d_task2 - d_task) / (d_task.mean().detach() + 1e-6)
                l_step = (dg_step - dt_step).abs().mean()
                moved = (dt_step.abs() > 0.01).float()
                l_dir = (F.softplus(-torch.sign(dt_step) * dg_step * 8.0) * moved).sum() / moved.sum().clamp_min(1.0)
                l_metric = l_metric + 2.0 * l_step + 0.5 * l_dir
            h = m.meaning.spectrum_entropy(alpha).mean()
            loss = l_metric + 2.0 * F.relu(0.60 - h) ** 2

            if m.quasimetric is not None:
                perm = torch.randperm(s.shape[0], device=self.device)
                s_rand = s[perm]
                loss = loss + m.quasimetric.contrastive_loss(s.detach(), s2.detach(), s_rand.detach())
            if m.value_head is not None:
                done_mask = (torch.norm(b["s2"][:, 2:4] - b["goal"], dim=-1) < train_buf.domain.GOAL_TOL).float()
                step_cost = torch.ones(s.shape[0], device=self.device, dtype=s.dtype)
                loss = loss + m.value_head.td_loss(
                    s.detach(),
                    s2.detach(),
                    s_g.detach(),
                    step_cost=step_cost,
                    done=done_mask,
                    gamma=0.95,
                    target_head=value_target,
                )
            if m.proposal is not None:
                loss = loss + m.proposal.loss(s.detach(), s_g.detach(), b["a"])

            if self._safe_step(opt3, loss, s3_params):
                self.state.history["s3"].append(float(loss.item()))
                if value_target is not None:
                    with torch.no_grad():
                        for p_t, p_cur in zip(value_target.parameters(), m.value_head.parameters()):
                            p_t.mul_(0.99).add_(p_cur.detach(), alpha=0.01)
            self.state.step = it + 1
        return self.state.history["s3"]

    def fit_stage2_and_3(self, train_buf: EpisodeBuffer, *, s2_steps: int = 80, s3_steps: int = 60, bs: int = 64) -> None:
        """快速象层接地（S2）与义层对齐（S3），同时拟合规范化统计。"""
        self.fit_stage2(train_buf, steps=s2_steps, bs=bs)
        self.fit_stage3(train_buf, steps=s3_steps, bs=bs)

    def fit_all(
        self,
        train_buf: EpisodeBuffer,
        *,
        s1_steps: int = 100,
        s2_steps: int = 80,
        s3_steps: int = 60,
        bs: int = 64,
        val_buf: Optional[EpisodeBuffer] = None,
        eval_every: int = 50,
        ckpt_path: Optional[str] = None,
        dec_w: float = 0.5,
        vicreg_w: float = 0.0,
        sigreg_w: float = 0.0,
        slow_feat_w: float = 0.0,
        causal_self: Optional[bool] = None,
    ) -> Dict[str, List[float]]:
        """依次运行 S1 / S2 / S3 全流程训练并返回历史损失字典。"""
        self.fit_stage1(
            train_buf,
            steps=s1_steps,
            bs=bs,
            val_buf=val_buf,
            eval_every=eval_every,
            ckpt_path=ckpt_path,
            dec_w=dec_w,
            vicreg_w=vicreg_w,
            sigreg_w=sigreg_w,
            slow_feat_w=slow_feat_w,
            causal_self=causal_self,
        )
        self.fit_stage2(train_buf, steps=s2_steps, bs=bs)
        self.fit_stage3(train_buf, steps=s3_steps, bs=bs, causal_self=causal_self)
        return self.state.history

    def save_train_state(self, path: str, opt: Optional[torch.optim.Optimizer] = None) -> str:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload: Dict[str, Any] = {
            "model_cfg": self.model_cfg.to_dict(),
            "model_state": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "stage": self.state.stage,
            "step": self.state.step,
            "best_val_loss": self.state.best_val_loss,
            "skipped_nan_steps": self.state.skipped_nan_steps,
            "history": self.state.history,
        }
        if opt is not None:
            payload["opt_state"] = opt.state_dict()
        torch.save(payload, path)
        return path

    @classmethod
    def resume_from(cls, path: str, *, device: str = "cpu", lr: float = 1e-3, seed: int = 0) -> "WXYTrainer":
        payload = torch.load(path, map_location=device, weights_only=False)
        cfg = ModelConfig.from_dict(payload["model_cfg"])
        trainer = cls(cfg, device=device, lr=lr, seed=seed)
        trainer.model.load_state_dict(payload["model_state"], strict=True)
        trainer.state = TrainCheckpoint(
            stage=str(payload["stage"]),
            step=int(payload["step"]),
            best_val_loss=float(payload["best_val_loss"]),
            skipped_nan_steps=int(payload.get("skipped_nan_steps", 0)),
            history=dict(payload.get("history", {"s1": [], "s2": [], "s3": [], "s4": []})),
        )
        return trainer

    def export_bundle(
        self,
        bundle_dir: str,
        *,
        plan_cfg: Optional[PlanConfig] = None,
        safety_cfg: Optional[SafetyConfig] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        m_cfg = extract_model_config(
            self.model,
            env=self.model_cfg.env,
            cin=self.model_cfg.cin,
            obs=self.model_cfg.obs,
            u_max=self.model_cfg.u_max,
            n_do=self.model_cfg.n_do,
        )
        return save_bundle(
            bundle_dir,
            self.model,
            model_cfg=m_cfg,
            plan_cfg=plan_cfg,
            safety_cfg=safety_cfg,
            metadata={
                "best_val_loss": self.state.best_val_loss,
                "skipped_nan_steps": self.state.skipped_nan_steps,
                **(metadata or {}),
            },
        )
