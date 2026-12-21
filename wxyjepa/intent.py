"""INTACT 意图头 G_η（共享 action-law 算子）——离散 do 字母表的等价实现。

对齐官方 zju3dv/INTACT-JEPA（module.py::IntentActionActor）的 best practice：

  * four-slot 特征语法   [z_t, m_t, z_t ⊙ m_t, A(a_{t-1})]
  * local / goal 两次调用共享同一模块与同一参数，只换 m_t：
      - local: m_t = z_{t+1} − z_t   （物理端点保留梯度：动作监督反向塑造编码器）
      - goal:  m_t = sg(z_g) − z_t   （目标端点 stop-gradient 锚，仅 z_t 侧有梯度）
  * 单次输出一个条件动作分布，用 proper scoring rule 训练：
      官方连续动作 = masked Gaussian NLL；本原型动作字母表是 33 个 do 符号，
      取其离散类比 = categorical NLL（cross-entropy）。
  * 不在 local 与 goal 两个端点之间加任何直接匹配损失（只共享同一个似然）。
  * 历史缺失（t=0）用专用 <none> 槽（官方：缺失历史零填充，再当普通输入）。
"""
import torch
import torch.nn as nn

from .model import D, N_DO


class IntentActor(nn.Module):
    def __init__(self, d=D, n_do=N_DO, act_emb=16, hidden=128, depth=2, dropout=0.0):
        super().__init__()
        if depth < 1:
            raise ValueError("IntentActor depth must be positive")
        self.d = d
        self.n_do = n_do
        self.pad_idx = n_do                      # 第 n_do 行 = <none>（t=0 无前驱动作）
        # A(·)：前驱 do 符号的嵌入。BN 前的零填充在离散场合落为 <none> 槽，初值置零。
        self.prev_emb = nn.Embedding(n_do + 1, act_emb)
        nn.init.normal_(self.prev_emb.weight, std=0.02)
        with torch.no_grad():
            self.prev_emb.weight[self.pad_idx].zero_()

        layers = [nn.Linear(3 * d + act_emb, hidden), nn.LayerNorm(hidden), nn.GELU()]
        for _ in range(depth - 1):
            layers += [nn.Dropout(dropout), nn.Linear(hidden, hidden),
                       nn.LayerNorm(hidden), nn.GELU()]
        layers.append(nn.Linear(hidden, n_do))
        self.net = nn.Sequential(*layers)

    def features(self, z, intent, prev_idx):
        if z.shape != intent.shape:
            raise ValueError(f"z and intent must have the same shape, got {z.shape} and {intent.shape}")
        pe = self.prev_emb(prev_idx.long())
        return torch.cat([z, intent, z * intent, pe], dim=-1)

    def forward(self, z, intent, prev_idx):
        """返回 33 类 logits（B, n_do）。"""
        return self.net(self.features(z, intent, prev_idx))

    @torch.no_grad()
    def probs(self, z, intent, prev_idx):
        return torch.softmax(self.forward(z, intent, prev_idx), dim=-1)