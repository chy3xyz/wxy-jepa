"""Roll-JEPA 的两个可借鉴组件（teee000/Roll-JEPA，arXiv 无，2026-12 开源）。

官方要点（models/policy.py, models/losses.py, configs/libero_unfreeze30_roll_jepa.yaml）：
  1. 时间分解循环预测器：共享 MLP f，按动作块把潜状态推进 K 步
     z_{k+1} = f(z_k, Proj(a_chunk_k))，只在终点与真实编码特征算 MSE（BPTT 贯穿 K 步）；
  2. 双端共享动作头：同一个动作 MLP 在当前端点 z_t（预测当前动作块）与未来端点
     z_future（预测下一段动作块）各调一次，L1 + 有效步 mask；两端梯度都回编码器；
  3. 无 EMA target、无 stop-gradient、无 SIGReg/VICReg 等防坍缩项——靠动作监督保差异；
  4. 推理时预测器整体移除，动作头只看当前特征（解耦部署）。

与官方差异（按本原型的离散/小帧设定）：
  - 动作已被归一化到 [-1,1]（除以 U_MAX）再算 L1，等价官方 normalize_action；
  - 双向层宽 192（官方 1024），2 层隐藏（官方 3 层），动作块 C 默认 4（官方 16）；
  - 未来特征 MSE 使用相对误差评估；预测器 step 与现有 m.pred 同接口，可直接塞进 CEM。
"""
import torch
import torch.nn as nn

from .model import D

A_DIM = 2
A_SCALE = 20.0      # 与 Predictor 的动作放大倍率一致


class RolloutPredictor(nn.Module):
    """时间分解循环预测器：共享 step MLP，K 步 BPTT，仅终点监督。"""

    def __init__(self, d=D, a_dim=A_DIM, hidden=192, k=4, dropout=0.0):
        super().__init__()
        self.k = int(k)
        self.action_proj = nn.Linear(a_dim, d)
        h = d + d
        self.net = nn.Sequential(
            nn.LayerNorm(h), nn.Linear(h, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.LayerNorm(hidden), nn.Linear(hidden, d),
        )

    def step(self, s, a):
        """单步：s (B,D)，a (B,2) -> s' (B,D)。CEM 里逐步调用；训练里被共享重复 K 次。"""
        x = torch.cat([s, self.action_proj(a * A_SCALE)], dim=-1)
        return self.net(x)

    def forward(self, s, actions):
        """actions: (B,K,2)。返回终点预测 z_hat (B,D)；梯度经 K 步共享参数回传（BPTT）。"""
        z = s
        for i in range(actions.shape[1]):
            z = self.step(z, actions[:, i])
        return z


class RollActionPolicy(nn.Module):
    """双端共享动作头：MLP(s, 义条件 goal_feat) -> 未来 C 步连续动作块（归一化到 [-1,1]）。"""

    def __init__(self, d=D, goal_dim=4, a_dim=A_DIM, chunk=4, hidden=192, dropout=0.08):
        super().__init__()
        self.chunk = int(chunk)
        self.a_dim = a_dim
        h = d + goal_dim
        self.net = nn.Sequential(
            nn.LayerNorm(h), nn.Linear(h, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.LayerNorm(hidden), nn.Linear(hidden, self.chunk * a_dim),
        )

    def forward(self, s, goal_feat):
        return self.net(torch.cat([s, goal_feat], dim=-1)).view(-1, self.chunk, self.a_dim)