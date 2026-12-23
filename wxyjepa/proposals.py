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
        solver: str = "euler",
        noise_scale: float = 1.0,
    ) -> Tensor:
        """从 `a_0 ~ noise_scale * N(0, I)` 出发经 Euler 或 Heun 二阶 ODE 积分至 `t=1`，返回 `(B, n_samples, a_dim)`。"""
        if n_samples <= 0:
            raise ValueError(f"n_samples must be positive, got {n_samples}")
        if n_steps <= 0:
            raise ValueError(f"n_steps must be positive, got {n_steps}")

        z, z_g = _ensure_2d(z, z_g)
        b = z.shape[0]
        dt = 1.0 / float(n_steps)

        cond_feat = self._encode_cond(z, z_g).unsqueeze(1)  # (B, 1, hidden_dim)
        a = torch.randn(b, n_samples, self.a_dim, device=z.device, dtype=z.dtype) * float(noise_scale)

        for step in range(n_steps):
            t0 = torch.full((1, 1), step * dt, device=z.device, dtype=z.dtype)
            t0_feat = self.t_proj(_sinusoidal_time_embedding(t0, self.time_dim)).unsqueeze(1)
            v0 = self._velocity_from_cond(a, t0_feat, cond_feat)
            if solver == "heun" and step < n_steps - 1:
                a_mid = a + dt * v0
                t1 = torch.full((1, 1), (step + 1) * dt, device=z.device, dtype=z.dtype)
                t1_feat = self.t_proj(_sinusoidal_time_embedding(t1, self.time_dim)).unsqueeze(1)
                v1 = self._velocity_from_cond(a_mid, t1_feat, cond_feat)
                a = a + 0.5 * dt * (v0 + v1)
            else:
                a = a + dt * v0

        return a.clamp(-float(u_max), float(u_max))


class _TemporalResBlock1D(nn.Module):
    """1D 时序残差块 + FiLM 条件调制（Diffusion Policy / Flow Policy 风格）。"""

    def __init__(self, channels: int, cond_dim: int, kernel_size: int = 3, groups: int = 8):
        super().__init__()
        g = min(groups, channels)
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad)
        self.gn1 = nn.GroupNorm(g, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad)
        self.gn2 = nn.GroupNorm(g, channels)
        self.film = nn.Linear(cond_dim, channels * 2)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        # x: (N, C, T), cond: (N, cond_dim)
        h = self.gn1(self.conv1(x))
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = F.silu(h * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1))
        h = F.silu(self.gn2(self.conv2(h)))
        return x + h


class TemporalFlowActionHead(nn.Module):
    """1D Temporal U-Net 条件 Rectified Flow 动作块提议头（支持 FiLM + Heun 二阶采样）。

    对外接口与 `FlowMatchingActionHead` 保持一致（动作块展平为 `a_dim = chunk * act_dim`），
    内部自动重塑为 `(B, act_dim, chunk)` 做多尺度 1D 时序卷积建模，确保长程轨迹平滑与模态一致。
    """

    def __init__(
        self,
        z_dim: int = 128,
        chunk: int = 16,
        act_dim: int = 2,
        channels: int = 128,
        cond_dim: int = 256,
        time_dim: int = 64,
        use_goal: bool = True,
    ):
        super().__init__()
        self.z_dim = int(z_dim)
        self.chunk = int(chunk)
        self.act_dim = int(act_dim)
        self.a_dim = self.chunk * self.act_dim
        self.channels = int(channels)
        self.cond_dim = int(cond_dim)
        self.time_dim = int(time_dim)
        self.use_goal = bool(use_goal)

        raw_cond_dim = 3 * self.z_dim if self.use_goal else self.z_dim
        self.cond_proj = nn.Sequential(
            nn.Linear(raw_cond_dim, self.cond_dim),
            nn.LayerNorm(self.cond_dim),
            nn.SiLU(),
        )
        self.time_proj = nn.Sequential(
            nn.Linear(self.time_dim, self.cond_dim),
            nn.SiLU(),
            nn.Linear(self.cond_dim, self.cond_dim),
        )

        self.in_conv = nn.Conv1d(self.act_dim, self.channels, kernel_size=3, padding=1)
        self.enc1 = _TemporalResBlock1D(self.channels, self.cond_dim, kernel_size=3)
        self.down = nn.Conv1d(self.channels, self.channels, kernel_size=3, stride=2, padding=1)
        self.mid = _TemporalResBlock1D(self.channels, self.cond_dim, kernel_size=3)
        self.up = nn.ConvTranspose1d(self.channels, self.channels, kernel_size=4, stride=2, padding=1)
        self.dec_fuse = nn.Conv1d(self.channels * 2, self.channels, kernel_size=1)
        self.dec1 = _TemporalResBlock1D(self.channels, self.cond_dim, kernel_size=3)
        self.out_conv = nn.Conv1d(self.channels, self.act_dim, kernel_size=3, padding=1)

    def _encode_cond(self, z: Tensor, z_g: Tensor) -> Tensor:
        if self.use_goal:
            raw = torch.cat([z, z_g, z_g - z], dim=-1)
        else:
            raw = z
        return self.cond_proj(raw)

    def _velocity_from_cond(self, a_flat: Tensor, t_feat: Tensor, cond_feat: Tensor) -> Tensor:
        # a_flat: (..., T * act_dim) -> (N, act_dim, T)
        orig_shape = a_flat.shape
        x = a_flat.reshape(-1, self.chunk, self.act_dim).transpose(1, 2)
        c = (cond_feat + t_feat).reshape(-1, self.cond_dim)

        h0 = self.in_conv(x)
        h1 = self.enc1(h0, c)
        hd = self.down(h1)
        hm = self.mid(hd, c)
        hu = self.up(hm)
        if hu.shape[-1] != h1.shape[-1]:
            hu = F.interpolate(hu, size=h1.shape[-1], mode="linear", align_corners=False)
        h = self.dec_fuse(torch.cat([hu, h1], dim=1))
        h = self.dec1(h, c)
        v = self.out_conv(h).transpose(1, 2).reshape(orig_shape)
        return v

    def forward(self, a_t: Tensor, t: Tensor, z: Tensor, z_g: Tensor) -> Tensor:
        z, z_g = _ensure_2d(z, z_g)
        t_emb = _sinusoidal_time_embedding(t.to(device=a_t.device, dtype=a_t.dtype), self.time_dim)
        t_feat = self.time_proj(t_emb)
        cond_feat = self._encode_cond(z, z_g)
        if a_t.dim() == 3:
            b, n, _ = a_t.shape
            cond_feat = cond_feat.unsqueeze(1).expand(b, n, -1)
            if t_feat.dim() == 2:
                t_feat = t_feat.unsqueeze(1).expand(b, n, -1)
        return self._velocity_from_cond(a_t, t_feat, cond_feat)

    def loss(self, z: Tensor, z_g: Tensor, a_target: Tensor) -> Tensor:
        z, z_g = _ensure_2d(z, z_g)
        if a_target.dim() == 1:
            a_target = a_target.unsqueeze(0)
        b = a_target.shape[0]
        # logit-normal 采样偏重中间时间步（SD3 / Pi0 风格），比均匀采样更稳
        t = torch.sigmoid(torch.randn(b, 1, device=a_target.device, dtype=a_target.dtype) * 0.8)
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
        solver: str = "heun",
        noise_scale: float = 1.0,
    ) -> Tensor:
        if n_samples <= 0:
            raise ValueError(f"n_samples must be positive, got {n_samples}")
        if n_steps <= 0:
            raise ValueError(f"n_steps must be positive, got {n_steps}")

        z, z_g = _ensure_2d(z, z_g)
        b = z.shape[0]
        dt = 1.0 / float(n_steps)

        cond_feat = self._encode_cond(z, z_g).unsqueeze(1).expand(b, n_samples, -1)
        a = torch.randn(b, n_samples, self.a_dim, device=z.device, dtype=z.dtype) * float(noise_scale)

        for step in range(n_steps):
            t0 = torch.full((1, 1), step * dt, device=z.device, dtype=z.dtype)
            t0_feat = self.time_proj(_sinusoidal_time_embedding(t0, self.time_dim)).unsqueeze(1).expand(b, n_samples, -1)
            v0 = self._velocity_from_cond(a, t0_feat, cond_feat)
            if solver == "heun" and step < n_steps - 1:
                a_mid = a + dt * v0
                t1 = torch.full((1, 1), (step + 1) * dt, device=z.device, dtype=z.dtype)
                t1_feat = self.time_proj(_sinusoidal_time_embedding(t1, self.time_dim)).unsqueeze(1).expand(b, n_samples, -1)
                v1 = self._velocity_from_cond(a_mid, t1_feat, cond_feat)
                a = a + 0.5 * dt * (v0 + v1)
            else:
                a = a + dt * v0

        return a.clamp(-float(u_max), float(u_max))


@torch.no_grad()
def filter_in_manifold(cands: Tensor, keep_k: int, knn: int = 4) -> Tensor:
    """按候选动作间局部 k-NN 密度过滤尾部离群轨迹，保留最高密度流形内的 `keep_k` 条候选。

    cands: `(N, a_dim)`，返回 `(min(N, keep_k), a_dim)`。
    """
    n = cands.shape[0]
    keep_k = min(int(keep_k), n)
    if keep_k >= n or n <= 2:
        return cands[:keep_k]
    dmat = torch.cdist(cands, cands, p=2)  # (N, N)
    k_eff = min(max(1, int(knn)), n - 1)
    # 跳过自身距离 0，取最近 k_eff 个邻居的平均距离作为局部密度代理（越小越靠近流形主簇）
    knn_dist = dmat.topk(k_eff + 1, largest=False, dim=-1).values[:, 1:].mean(dim=-1)
    keep_idx = knn_dist.topk(keep_k, largest=False).indices
    return cands[keep_idx]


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
