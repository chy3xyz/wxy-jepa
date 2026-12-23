"""WXY-JEPA 多峰连续动作提议生成器（Flow Matching 与 GMM）。

提供两类纯 PyTorch、零额外依赖的条件多峰连续动作提议头，用于在给定当前潜状态 `z`
与目标潜状态 `z_g` 时，生成覆盖多个可行模态的有界候选动作集合 `[-u_max, u_max]`：

- `FlowMatchingActionHead`: 轻量条件 Rectified Flow 速度场网络，经 Euler ODE 积分采样。
- `GMMActionHead`: 超快 `n_modes` 分量对角高斯混合模型，经精确 `logsumexp` NLL 训练。
"""

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _ensure_2d(z: Tensor, z_g: Tensor) -> Tuple[Tensor, Tensor]:
    """将单样本 `(z_dim,)` 统一为 `(1, z_dim)`，并校验批次维度一致。"""
    if z.dim() == 1:
        z = z.unsqueeze(0)
    if z_g.dim() == 1:
        z_g = z_g.unsqueeze(0)
    if z.dim() != 2 or z_g.dim() != 2:
        raise ValueError(f"Expected 1D or 2D latent tensors, got z={tuple(z.shape)}, z_g={tuple(z_g.shape)}")
    if z.shape != z_g.shape:
        raise ValueError(f"Shape mismatch between z={tuple(z.shape)} and z_g={tuple(z_g.shape)}")
    return z, z_g


def _sinusoidal_time_embedding(t: Tensor, dim: int) -> Tensor:
    """将连续时间标量 `t in [0, 1]` 映射为正弦时间嵌入，返回 `(..., dim)`。"""
    if t.dim() == 0:
        t = t.view(1, 1)
    elif t.dim() == 1:
        t = t.unsqueeze(-1)
    half = dim // 2
    denom = max(half - 1, 1)
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / denom
    )
    # t ∈ [0, 1] 乘以 1000 使频率覆盖 [0.1, 1000] rad，提升区间内时间分辨力
    args = (t * 1000.0) * freqs
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class FlowMatchingActionHead(nn.Module):
    """条件 Rectified Flow 连续动作提议头。

    速度场 `v_theta(a_t, t, z, z_g)` 使用正弦时间嵌入 + LayerNorm + SiLU MLP；
    输入投影拆分为动作/时间/条件三支路相加，等价于拼接投影，同时允许采样时缓存条件分支以降低 CPU 延迟。
    """

    def __init__(
        self,
        z_dim: int = 64,
        a_dim: int = 2,
        hidden_dim: int = 128,
        time_dim: int = 32,
    ):
        super().__init__()
        self.z_dim = int(z_dim)
        self.a_dim = int(a_dim)
        self.hidden_dim = int(hidden_dim)
        self.time_dim = int(time_dim)

        self.a_proj = nn.Linear(self.a_dim, self.hidden_dim)
        self.t_proj = nn.Linear(self.time_dim, self.hidden_dim, bias=False)
        self.cond_proj = nn.Linear(3 * self.z_dim, self.hidden_dim, bias=False)

        self.norm1 = nn.LayerNorm(self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.norm2 = nn.LayerNorm(self.hidden_dim)
        self.out = nn.Linear(self.hidden_dim, self.a_dim)

    def _encode_cond(self, z: Tensor, z_g: Tensor) -> Tensor:
        cond = torch.cat([z, z_g, z_g - z], dim=-1)
        return self.cond_proj(cond)

    def _velocity_from_cond(self, a_t: Tensor, t_feat: Tensor, cond_feat: Tensor) -> Tensor:
        h = F.silu(self.norm1(self.a_proj(a_t) + t_feat + cond_feat))
        h = F.silu(self.norm2(self.fc2(h)))
        return self.out(h)

    def forward(self, a_t: Tensor, t: Tensor, z: Tensor, z_g: Tensor) -> Tensor:
        """预测速度场 `v_theta(a_t, t, z, z_g)`，返回与 `a_t` 同形状的速度张量。"""
        z, z_g = _ensure_2d(z, z_g)
        t_emb = _sinusoidal_time_embedding(t.to(device=a_t.device, dtype=a_t.dtype), self.time_dim)
        t_feat = self.t_proj(t_emb)
        cond_feat = self._encode_cond(z, z_g)
        if a_t.dim() == 3:
            # 兼容 (B, N, a_dim) 批量多样本输入
            cond_feat = cond_feat.unsqueeze(1)
            if t_feat.dim() == 2:
                t_feat = t_feat.unsqueeze(1)
        return self._velocity_from_cond(a_t, t_feat, cond_feat)

    def loss(self, z: Tensor, z_g: Tensor, a_target: Tensor) -> Tensor:
        """Rectified Flow 速度场回归损失：`E[||v_theta(a_t, t, z, z_g) - (a_target - a_0)||^2]`。"""
        z, z_g = _ensure_2d(z, z_g)
        if a_target.dim() == 1:
            a_target = a_target.unsqueeze(0)
        b = a_target.shape[0]
        t = torch.rand(b, 1, device=a_target.device, dtype=a_target.dtype)
        a_0 = torch.randn_like(a_target)
        a_t = (1.0 - t) * a_0 + t * a_target
        u_t = a_target - a_0
        v_pred = self.forward(a_t, t, z, z_g)
        return F.mse_loss(v_pred, u_t)

    @torch.no_grad()
    def sample(
        self,
        z: Tensor,
        z_g: Tensor,
        n_samples: int = 16,
        n_steps: int = 6,
        u_max: float = 1.0,
    ) -> Tensor:
        """从 `a_0 ~ N(0, I)` 出发经 Euler ODE 积分至 `t=1`，返回 `(B, n_samples, a_dim)`。"""
        if n_samples <= 0:
            raise ValueError(f"n_samples must be positive, got {n_samples}")
        if n_steps <= 0:
            raise ValueError(f"n_steps must be positive, got {n_steps}")

        z, z_g = _ensure_2d(z, z_g)
        b = z.shape[0]
        dt = 1.0 / float(n_steps)

        cond_feat = self._encode_cond(z, z_g).unsqueeze(1)  # (B, 1, hidden_dim)
        a = torch.randn(b, n_samples, self.a_dim, device=z.device, dtype=z.dtype)

        for step in range(n_steps):
            t = torch.full((1, 1), step * dt, device=z.device, dtype=z.dtype)
            t_feat = self.t_proj(_sinusoidal_time_embedding(t, self.time_dim)).unsqueeze(1)  # (1, 1, hidden_dim)
            v = self._velocity_from_cond(a, t_feat, cond_feat)
            a = a + dt * v

        return a.clamp(-float(u_max), float(u_max))


class GMMActionHead(nn.Module):
    """超快 `n_modes` 分量对角高斯混合连续动作提议头。

    输入 `[z, z_g, z_g - z]`，输出混合权重 logits `(B, M)`、各模态均值 `(B, M, a_dim)`
    与对数标准差 `(B, M, a_dim)`。
    """

    def __init__(
        self,
        z_dim: int = 64,
        a_dim: int = 2,
        n_modes: int = 4,
        hidden_dim: int = 128,
        min_log_std: float = -4.0,
        max_log_std: float = 0.5,
    ):
        super().__init__()
        if n_modes <= 0:
            raise ValueError(f"n_modes must be positive, got {n_modes}")
        self.z_dim = int(z_dim)
        self.a_dim = int(a_dim)
        self.n_modes = int(n_modes)
        self.hidden_dim = int(hidden_dim)
        self.min_log_std = float(min_log_std)
        self.max_log_std = float(max_log_std)

        self.backbone = nn.Sequential(
            nn.Linear(3 * self.z_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.logits_head = nn.Linear(self.hidden_dim, self.n_modes)
        self.means_head = nn.Linear(self.hidden_dim, self.n_modes * self.a_dim)
        self.log_stds_head = nn.Linear(self.hidden_dim, self.n_modes * self.a_dim)

    def forward(self, z: Tensor, z_g: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """返回 `(logits: (B, M), means: (B, M, a_dim), log_stds: (B, M, a_dim))`。"""
        z, z_g = _ensure_2d(z, z_g)
        b = z.shape[0]
        feat = torch.cat([z, z_g, z_g - z], dim=-1)
        h = self.backbone(feat)
        logits = self.logits_head(h)
        means = self.means_head(h).view(b, self.n_modes, self.a_dim)
        log_stds = self.log_stds_head(h).view(b, self.n_modes, self.a_dim).clamp(
            self.min_log_std, self.max_log_std
        )
        return logits, means, log_stds

    def loss(self, z: Tensor, z_g: Tensor, a_target: Tensor) -> Tensor:
        """经 `logsumexp` 计算精确对角高斯混合负对数似然（NLL）。"""
        z, z_g = _ensure_2d(z, z_g)
        if a_target.dim() == 1:
            a_target = a_target.unsqueeze(0)
        logits, means, log_stds = self.forward(z, z_g)
        log_pi = F.log_softmax(logits, dim=-1)  # (B, M)
        a = a_target.unsqueeze(1)  # (B, 1, a_dim)
        inv_var = torch.exp(-2.0 * log_stds)
        log_comp = -0.5 * (
            ((a - means) ** 2) * inv_var + 2.0 * log_stds + math.log(2.0 * math.pi)
        ).sum(dim=-1)  # (B, M)
        log_prob = torch.logsumexp(log_pi + log_comp, dim=-1)  # (B,)
        return -log_prob.mean()

    @torch.no_grad()
    def sample(
        self,
        z: Tensor,
        z_g: Tensor,
        n_samples: int = 16,
        u_max: float = 1.0,
        include_means: bool = True,
    ) -> Tensor:
        """采样 `n_samples` 个多峰候选动作 `(B, n_samples, a_dim)` 并裁剪至 `[-u_max, u_max]`。"""
        if n_samples <= 0:
            raise ValueError(f"n_samples must be positive, got {n_samples}")

        z, z_g = _ensure_2d(z, z_g)
        logits, means, log_stds = self.forward(z, z_g)
        b, m, d = means.shape
        u_bound = float(u_max)

        if include_means and n_samples <= m:
            top_idx = logits.topk(n_samples, dim=-1).indices  # (B, n_samples)
            gather_idx = top_idx.unsqueeze(-1).expand(b, n_samples, d)
            return torch.gather(means, 1, gather_idx).clamp(-u_bound, u_bound)

        n_rand = n_samples - m if include_means else n_samples
        probs = F.softmax(logits, dim=-1)
        comp_idx = torch.multinomial(probs, num_samples=n_rand, replacement=True)  # (B, n_rand)
        gather_idx = comp_idx.unsqueeze(-1).expand(b, n_rand, d)

        sel_means = torch.gather(means, 1, gather_idx)
        sel_stds = torch.exp(torch.gather(log_stds, 1, gather_idx))
        rand_samples = sel_means + sel_stds * torch.randn_like(sel_means)

        if include_means:
            samples = torch.cat([means, rand_samples], dim=1)
        else:
            samples = rand_samples
        return samples.clamp(-u_bound, u_bound)
