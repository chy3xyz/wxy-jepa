"""推理导出与延迟压测工具（TorchScript / ONNX / 静态单步图封装）。

特点：
- WXYStepModule 把编码、预测、义尺度评分与物层不确定性封装为纯静态张量前向图，
  不含任何 Python 动态分支或字典，可直接通过 TorchScript (.ts.pt) 或 ONNX 导出部署。
"""

import time
from typing import Callable, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from .model import WXYJEPA


class WXYStepModule(nn.Module):
    """纯静态张量单步决策图：输入 (obs, goal_obs, cand_actions) -> (best_action, costs, u_matter, u_goal_matter)。"""

    def __init__(self, model: WXYJEPA, use_roll: bool = False, use_quasimetric: bool = False):
        super().__init__()
        self.model = model
        self.use_roll = bool(use_roll and getattr(model, "roll", None) is not None)
        self.roll_k = int(model.roll.k) if self.use_roll else 1
        self.use_quasimetric = bool(use_quasimetric and getattr(model, "quasimetric", None) is not None)
        self.use_value_head = bool(getattr(model, "value_head", None) is not None)
        self.no_priv_state = bool(model.no_priv_state)
        self.no_priv_goal = bool(model.no_priv_goal)

    def forward(
        self,
        obs: torch.Tensor,
        goal_obs: torch.Tensor,
        cand_actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        obs          : (B, C, H, W)
        goal_obs     : (B, C, H, W)
        cand_actions : (B, K, a_dim)
        返回:
          best_action   : (B, a_dim)
          costs         : (B, K)
          u_matter      : (B,)
          u_goal_matter : (B,)
        """
        B, K, A = cand_actions.shape
        s = self.model.enc(obs)
        s_g = self.model.enc_t(goal_obs)

        s_exp = s.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
        sg_exp = s_g.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
        act_flat = cand_actions.reshape(B * K, A)

        if self.use_roll and self.model.roll is not None:
            rep = act_flat.unsqueeze(1).expand(B * K, self.roll_k, A)
            p = self.model.roll(s_exp, rep)
        else:
            p = self.model.pred(s_exp, act_flat)

        if self.use_quasimetric and self.model.quasimetric is not None:
            cost_flat = self.model.quasimetric.dist(p, sg_exp)
            if self.use_value_head and self.model.value_head is not None:
                cost_flat = cost_flat + 0.5 * self.model.value_head(p, sg_exp)
            costs = cost_flat.reshape(B, K)
        else:
            if self.no_priv_state:
                gf = self.model.goal_proj(s_g - s)
            elif self.no_priv_goal:
                pb = self.model.readout(s)[:, 2:4]
                zero_gl = torch.zeros(B, 2, device=obs.device, dtype=obs.dtype)
                gf = torch.cat([zero_gl, pb - zero_gl], dim=-1)
            else:
                gf = torch.zeros(B, 4, device=obs.device, dtype=obs.dtype)
            alpha = self.model.meaning.alpha(s, gf)
            al_exp = alpha.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
            costs = self.model.meaning.dist(p, sg_exp, al_exp).reshape(B, K)
        best_idx = costs.argmin(dim=1)
        batch_idx = torch.arange(B, device=obs.device)
        best_action = cand_actions[batch_idx, best_idx]

        o_hat = self.model.dec(s)
        u_matter = torch.norm((o_hat - obs).flatten(1), dim=1) / (torch.norm(obs.flatten(1), dim=1) + 1e-6)
        og_hat = self.model.dec(s_g)
        u_goal_matter = torch.norm((og_hat - goal_obs).flatten(1), dim=1) / (torch.norm(goal_obs.flatten(1), dim=1) + 1e-6)
        return best_action, costs, u_matter, u_goal_matter


@torch.no_grad()
def export_program(
    model: WXYJEPA,
    out_path: str,
    *,
    obs_shape: Tuple[int, int, int] = (2, 32, 32),
    a_dim: int = 2,
    k: int = 8,
    use_roll: bool = False,
    use_quasimetric: bool = False,
    device: str = "cpu",
) -> Tuple[str, float]:
    """导出独立部署图（PyTorch 2.x 优先使用 torch.export.export -> .pt2，低版本回退 torch.jit.trace）。"""
    dev = torch.device(device)
    model_eval = model.to(dev).eval()
    wrapper = WXYStepModule(model_eval, use_roll=use_roll, use_quasimetric=use_quasimetric).to(dev).eval()
    c, h, w = obs_shape
    obs = torch.rand(1, c, h, w, device=dev)
    g_obs = torch.rand(1, c, h, w, device=dev)
    cands = torch.randn(1, k, a_dim, device=dev) * 0.05

    eager_out = wrapper(obs, g_obs, cands)
    if hasattr(torch, "export") and hasattr(torch.export, "export"):
        ep = torch.export.export(wrapper, (obs, g_obs, cands))
        torch.export.save(ep, out_path)
        reloaded = torch.export.load(out_path).module()
        exp_out = reloaded(obs, g_obs, cands)
    else:
        traced = torch.jit.freeze(torch.jit.trace(wrapper, (obs, g_obs, cands)))
        traced.save(out_path)
        reloaded = torch.jit.load(out_path, map_location=dev)
        exp_out = reloaded(obs, g_obs, cands)
    max_diff = max(float((a - b).abs().max()) for a, b in zip(eager_out, exp_out))
    return out_path, max_diff


export_torchscript = export_program


@torch.no_grad()
def export_onnx(
    model: WXYJEPA,
    out_path: str,
    *,
    obs_shape: Tuple[int, int, int] = (2, 32, 32),
    a_dim: int = 2,
    k: int = 8,
    use_roll: bool = False,
    use_quasimetric: bool = False,
    opset: int = 17,
) -> str:
    """导出 ONNX 推理图（需环境安装 onnx 包）。"""
    wrapper = WXYStepModule(
        model.to("cpu").eval(),
        use_roll=use_roll,
        use_quasimetric=use_quasimetric,
    ).eval()
    c, h, w = obs_shape
    obs = torch.rand(1, c, h, w)
    g_obs = torch.rand(1, c, h, w)
    cands = torch.randn(1, k, a_dim) * 0.05
    torch.onnx.export(
        wrapper,
        (obs, g_obs, cands),
        out_path,
        input_names=["obs", "goal_obs", "cand_actions"],
        output_names=["best_action", "costs", "u_matter", "u_goal_matter"],
        dynamic_axes={"obs": {0: "batch"}, "goal_obs": {0: "batch"}, "cand_actions": {0: "batch", 1: "k"}},
        opset_version=opset,
    )
    return out_path


@torch.no_grad()
def benchmark_latency(fn: Callable[[], object], *, n_warmup: int = 10, n_runs: int = 100) -> Dict[str, float]:
    """压测单步推理延迟，返回 P50/P95/P99 (ms) 与平均吞吐 (Hz)。"""
    for _ in range(n_warmup):
        fn()
    times_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": mean_ms,
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "hz": float(1000.0 / max(mean_ms, 1e-6)),
    }
