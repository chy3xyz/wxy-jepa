"""生产级推理 SDK（WXYAgent）与在线安全护栏（RuntimeSafetyGuard）。

典型用法：
    agent = WXYAgent.from_bundle("results/bundle_pusht_v2", device="cpu")
    res = agent.act(obs, goal_obs)
    if res.abstain:
        ...  # 安全停机 / 切回传统控制器
"""

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from .bundle import load_bundle
from .config import ModelConfig, PlanConfig, SafetyConfig
from .model import N_DO, WXYJEPA
from .planners import ActionResult, WXYPlanner


class RuntimeSafetyGuard:
    """在线三源安全护栏：负责输入有效性熔断、不确定性拒答与安全降级动作生成。"""

    def __init__(
        self,
        cfg: Optional[SafetyConfig] = None,
        fallback_fn: Optional[Callable[[ActionResult], np.ndarray]] = None,
    ):
        self.cfg = (cfg or SafetyConfig()).validate()
        self.fallback_fn = fallback_fn
        self._last_safe_action: Optional[np.ndarray] = None

    def check_inputs(self, obs: torch.Tensor, goal_obs: torch.Tensor, expected_shape: Tuple[int, int, int]) -> Optional[str]:
        for name, t in (("obs", obs), ("goal_obs", goal_obs)):
            if not torch.is_tensor(t):
                return f"{name} 必须为 torch.Tensor"
            if not torch.isfinite(t).all():
                return f"{name} 包含 NaN 或 Inf"
            shape = tuple(t.shape[-3:]) if t.ndim in (3, 4) else tuple(t.shape)
            if shape != expected_shape:
                return f"{name} 形状 {shape} 与模型期望 {expected_shape} 不一致"
        return None

    def apply(self, result: ActionResult) -> ActionResult:
        if not self.cfg.enabled:
            self._last_safe_action = result.action.copy()
            return result

        reason = ""
        unc = result.uncertainty
        if self.cfg.abstain_threshold is not None and unc.get("u_total", 0.0) > self.cfg.abstain_threshold:
            reason = f"u_total={unc['u_total']:.4f} > threshold={self.cfg.abstain_threshold:.4f}"
        elif self.cfg.max_u_matter is not None and unc.get("u_matter", 0.0) > self.cfg.max_u_matter:
            reason = f"u_matter={unc['u_matter']:.4f} > max_u_matter={self.cfg.max_u_matter:.4f}"
        elif self.cfg.max_u_goal_matter is not None and unc.get("u_goal_matter", 0.0) > self.cfg.max_u_goal_matter:
            reason = f"u_goal_matter={unc['u_goal_matter']:.4f} > max_u_goal_matter={self.cfg.max_u_goal_matter:.4f}"

        if not reason:
            self._last_safe_action = result.action.copy()
            return result

        if self.cfg.fallback == "custom" and self.fallback_fn is not None:
            safe_act = np.asarray(self.fallback_fn(result), dtype=np.float32)
        elif self.cfg.fallback == "hold" and self._last_safe_action is not None:
            safe_act = self._last_safe_action.copy()
        else:
            safe_act = np.zeros_like(result.action, dtype=np.float32)

        return ActionResult(
            action=safe_act,
            mode=result.mode,
            uncertainty=result.uncertainty,
            abstain=True,
            reason=reason,
            latency_ms=result.latency_ms,
            chosen_do=0,
        )


class WXYAgent:
    """生产级对外推理代理：一行加载自描述 Bundle，内置安全护栏与延迟监控。"""

    def __init__(
        self,
        model: WXYJEPA,
        model_cfg: ModelConfig,
        plan_cfg: Optional[PlanConfig] = None,
        *,
        device: str = "cpu",
        fallback_fn: Optional[Callable[[ActionResult], np.ndarray]] = None,
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.model_cfg = model_cfg.validate()
        self.plan_cfg = (plan_cfg or PlanConfig()).validate()
        self.planner = WXYPlanner(
            self.model,
            self.plan_cfg,
            u_max=self.model_cfg.u_max,
            device=self.device,
        )
        self.guard = RuntimeSafetyGuard(self.plan_cfg.safety, fallback_fn=fallback_fn)
        self._prev_do: int = N_DO
        self._prev_action: np.ndarray = np.zeros(self.model_cfg.a_dim, dtype=np.float32)
        self._s_hist: List[torch.Tensor] = []
        self._a_hist: List[torch.Tensor] = []
        self._latencies_ms: List[float] = []
        self._abstain_count: int = 0
        self._step_count: int = 0

    @classmethod
    def from_bundle(
        cls,
        bundle_dir: str,
        *,
        device: str = "cpu",
        plan_cfg: Optional[PlanConfig] = None,
        fallback_fn: Optional[Callable[[ActionResult], np.ndarray]] = None,
    ) -> "WXYAgent":
        model, m_cfg, loaded_plan_cfg, _ = load_bundle(bundle_dir, device=device)
        return cls(
            model,
            m_cfg,
            plan_cfg or loaded_plan_cfg,
            device=device,
            fallback_fn=fallback_fn,
        )

    def reset(self) -> None:
        """新 episode 开始时重置前驱动作状态与时序历史缓存。"""
        self._prev_do = N_DO
        self._prev_action = np.zeros(self.model_cfg.a_dim, dtype=np.float32)
        self._s_hist.clear()
        self._a_hist.clear()

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        goal_obs: torch.Tensor,
        *,
        mode: Optional[str] = None,
        state: Optional[torch.Tensor] = None,
        goal: Optional[torch.Tensor] = None,
    ) -> ActionResult:
        """在线单步决策：输入校验 -> 三源规划 -> 不确定性安全护栏 -> 返回 ActionResult。"""
        expected = (self.model_cfg.cin, self.model_cfg.obs, self.model_cfg.obs)
        err = self.guard.check_inputs(obs, goal_obs, expected)
        self._step_count += 1
        if err is not None:
            self._abstain_count += 1
            return ActionResult(
                action=np.zeros(self.model_cfg.a_dim, dtype=np.float32),
                mode=mode or self.plan_cfg.mode,
                uncertainty={"u_total": float("inf")},
                abstain=True,
                reason=f"invalid_input: {err}",
                latency_ms=0.0,
                chosen_do=0,
            )

        s_hist: Optional[torch.Tensor] = None
        a_hist: Optional[torch.Tensor] = None
        if self.model.temporal_pred is not None and self._s_hist and self._a_hist:
            s_hist = torch.stack(self._s_hist, dim=0).unsqueeze(0)
            a_hist = torch.stack(self._a_hist, dim=0).unsqueeze(0)

        res = self.planner.plan_step(
            obs,
            goal_obs,
            mode=mode,
            state=state,
            goal=goal,
            prev_do=self._prev_do,
            prev_action=self._prev_action,
            compute_uncertainty=self.guard.cfg.enabled,
            s_hist=s_hist,
            a_hist=a_hist,
        )
        guarded = self.guard.apply(res)
        self._latencies_ms.append(guarded.latency_ms)
        if guarded.abstain:
            self._abstain_count += 1
        else:
            self._prev_action = guarded.action.copy()
            if guarded.chosen_do is not None:
                self._prev_do = guarded.chosen_do
        if self.model.temporal_pred is not None:
            o = obs.to(self.device, dtype=torch.float32)
            if o.ndim == 3:
                o = o.unsqueeze(0)
            s_cur = self.model.enc(o)[0].detach()
            a_cur = torch.as_tensor(guarded.action, dtype=torch.float32, device=self.device)
            self._s_hist.append(s_cur)
            self._a_hist.append(a_cur)
            max_ctx = int(getattr(self.model.temporal_pred, "max_ctx", 8))
            if len(self._s_hist) > max_ctx:
                self._s_hist = self._s_hist[-max_ctx:]
            if len(self._a_hist) > max_ctx:
                self._a_hist = self._a_hist[-max_ctx:]
        return guarded

    def stats(self) -> Dict[str, float]:
        """返回在线运行统计指标（步数、拒答率、P50/P99 延迟 ms）。"""
        lats = np.asarray(self._latencies_ms, dtype=np.float64)
        return {
            "steps": float(self._step_count),
            "abstain_count": float(self._abstain_count),
            "abstain_rate": float(self._abstain_count / max(self._step_count, 1)),
            "latency_p50_ms": float(np.percentile(lats, 50)) if len(lats) else 0.0,
            "latency_p99_ms": float(np.percentile(lats, 99)) if len(lats) else 0.0,
        }
