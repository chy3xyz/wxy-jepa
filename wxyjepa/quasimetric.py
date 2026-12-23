"""非对称拟度量义空间（IQE 风格）与 TD-MPC2 风格长程目标价值头。

提供两个纯 PyTorch 组件，用于长程规划与方向敏感可达性建模：

1. ``QuasimetricMeaning``：Interval Quasimetric Embedding（IQE）风格的潜空间拟度量。
   将潜状态映射为分组表示 ``u = phi(z)``（形状 ``(B, n_groups, group_dim)``），
   每组距离定义为 ``f_g(x, y) = max_j relu(u_{x,g,j} - u_{y,g,j})``，再以非负可学习权重求和：
     - 严格自反零距离：``d(x, x) == 0``
     - 严格非负性：``d(x, y) >= 0``
     - 严格三角不等式：``d(x, z) <= d(x, y) + d(y, z)``
     - 一般非对称性：``d(x, y) != d(y, x)``（刻画单向不可逆转移）

2. ``GoalValueHead``：TD-MPC2 风格的隐式目标条件 cost-to-go 估计器 ``V(z, z_g) >= 0``。
   数值越低表示越接近目标，与规划器代价最小化约定一致，支持标准 Bellman Huber TD 备份损失。
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class QuasimetricMeaning(nn.Module):
    """非对称拟度量义空间（IQE / max-ReLU 潜距离）。"""

    def __init__(
        self,
        z_dim: int = 64,
        n_groups: int = 8,
        group_dim: int = 8,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        if z_dim <= 0 or n_groups <= 0 or group_dim <= 0 or hidden_dim <= 0:
            raise ValueError("z_dim, n_groups, group_dim, hidden_dim must all be positive")

        self.z_dim = int(z_dim)
        self.n_groups = int(n_groups)
        self.group_dim = int(group_dim)
        self.hidden_dim = int(hidden_dim)

        self.phi = nn.Sequential(
            nn.Linear(self.z_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.n_groups * self.group_dim),
        )
        # 非负组权重：经 softplus 映射并按组数归一化，保证严格非负与稳定初始尺度
        self.weight_logits = nn.Parameter(torch.zeros(self.n_groups))

    def embed(self, z: Tensor) -> Tensor:
        """将潜状态 ``z`` 投影为分组拟度量嵌入 ``u``，形状 ``(..., n_groups, group_dim)``。"""
        return self.phi(z).unflatten(-1, (self.n_groups, self.group_dim))

    def group_weights(self) -> Tensor:
        """返回严格非负的组权重，形状 ``(n_groups,)``。"""
        return F.softplus(self.weight_logits) / self.n_groups

    def dist(self, z_from: Tensor, z_to: Tensor) -> Tensor:
        """计算有向拟度量距离 ``d(z_from, z_to)``，返回形状 ``(B,)``（或匹配前导批维）。"""
        if z_from.shape != z_to.shape:
            raise ValueError(
                f"z_from and z_to must have the same shape, got {tuple(z_from.shape)} and {tuple(z_to.shape)}"
            )
        u_from = self.embed(z_from)
        u_to = self.embed(z_to)
        # f_g(x, y) = max_j relu(u_{x,g,j} - u_{y,g,j})
        group_dist = F.relu(u_from - u_to).amax(dim=-1)
        weights = self.group_weights()
        return (group_dist * weights).sum(dim=-1)

    def forward(self, z_from: Tensor, z_to: Tensor) -> Tensor:
        """等价于 ``dist(z_from, z_to)``。"""
        return self.dist(z_from, z_to)

    def contrastive_loss(
        self,
        z_t: Tensor,
        z_next: Tensor,
        z_rand: Tensor,
        margin: float = 1.0,
    ) -> Tensor:
        """有向对比损失：将单步可达距离 ``d(z_t, z_next)`` 拉向 1.0，同时推开随机/逆向对 ``d(z_t, z_rand)``。"""
        d_pos = self.dist(z_t, z_next)
        d_neg = self.dist(z_t, z_rand)
        pos_loss = F.smooth_l1_loss(d_pos, torch.ones_like(d_pos))
        # 因 d_pos >= 0，d_pos.detach() + margin 既保证 d_neg 超过 margin，也保持与正样本的间隔
        neg_loss = F.relu(d_pos.detach() + margin - d_neg).mean()
        return pos_loss + neg_loss


class GoalValueHead(nn.Module):
    """TD-MPC2 风格的隐式目标条件代价估计头 ``V(z, z_g) >= 0``（越低越接近目标）。"""

    def __init__(
        self,
        z_dim: int = 64,
        hidden_dim: int = 256,
        depth: int = 2,
    ) -> None:
        super().__init__()
        if z_dim <= 0 or hidden_dim <= 0 or depth < 1:
            raise ValueError("z_dim, hidden_dim, and depth must be positive")

        self.z_dim = int(z_dim)
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)

        layers: list[nn.Module] = [
            nn.Linear(4 * self.z_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        ]
        for _ in range(self.depth - 1):
            layers.extend(
                [
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    nn.LayerNorm(self.hidden_dim),
                    nn.SiLU(),
                ]
            )
        layers.append(nn.Linear(self.hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, z: Tensor, z_g: Tensor) -> Tensor:
        """估计从 ``z`` 到目标 ``z_g`` 的非负 cost-to-go，返回形状 ``(B,)``（或匹配前导批维）。"""
        if z.shape != z_g.shape:
            raise ValueError(
                f"z and z_g must have the same shape, got {tuple(z.shape)} and {tuple(z_g.shape)}"
            )
        feat = torch.cat([z, z_g, z_g - z, z * z_g], dim=-1)
        return F.softplus(self.net(feat).squeeze(-1))

    def td_loss(
        self,
        z_t: Tensor,
        z_next: Tensor,
        z_g: Tensor,
        step_cost: Tensor,
        done: Tensor,
        gamma: float = 0.95,
        target_head: Optional["GoalValueHead"] = None,
    ) -> Tensor:
        """计算 Bellman 备份 Huber 损失：``Huber(V(z_t, z_g), step_cost + (1 - done) * gamma * V_target(z_next, z_g))``。"""
        v_pred = self.forward(z_t, z_g)
        target_module = self if target_head is None else target_head
        with torch.no_grad():
            v_next = target_module(z_next, z_g)
        cost = step_cost.to(device=v_pred.device, dtype=v_pred.dtype).reshape_as(v_pred)
        done_f = done.to(device=v_pred.device, dtype=v_pred.dtype).reshape_as(v_pred)
        td_target = (cost + (1.0 - done_f) * gamma * v_next).detach()
        return F.huber_loss(v_pred, td_target)

    def pessimistic_loss(
        self,
        z_pos: Tensor,
        z_neg: Tensor,
        z_g: Tensor,
        target_pos: Tensor,
        margin: float = 0.20,
        neg_weight: float = 0.5,
    ) -> Tensor:
        """悲观负样本校准损失：正转移回归真实 cost-to-go，同时压制错误动作预测态被误判为低代价。"""
        v_pos = self.forward(z_pos, z_g)
        v_neg = self.forward(z_neg, z_g)
        t_pos = target_pos.to(device=v_pos.device, dtype=v_pos.dtype).reshape_as(v_pos)
        l_pos = F.smooth_l1_loss(v_pos, t_pos)
        l_neg = F.relu(t_pos.detach() + float(margin) - v_neg).pow(2).mean()
        return l_pos + float(neg_weight) * l_neg
