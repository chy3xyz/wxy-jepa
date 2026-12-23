"""WXY-JEPA 三层模块：物（L0）/ 象（L1）/ 义（L2）。"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import env

D = 64          # 物层潜维
ZD = 16         # 象层离散码维（必须够宽：8 维时 lift 的误差盖过单步位移）
LEVELS = 16     # FSQ 每维级数 -> 码本 16^16
N_ATOM = 8      # 义原子数
N_DO = env.N_DO          # 33：16 方向 × 2 幅度 + 驻留


def _cbr(cin, cout, k, s):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, (k - 1) // 2), nn.GroupNorm(4, cout), nn.SiLU())


class Encoder(nn.Module):
    def __init__(self, d=D, cin=2, obs=32):
        super().__init__()
        blocks = [_cbr(cin, 16, 4, 2), _cbr(16, 32, 4, 2), _cbr(32, 64, 4, 2)]  # /8
        feat = 64 * (obs // 8) * (obs // 8)
        if obs >= 64:                      # 视觉域：再降一次到 /16，控制全连接宽度
            blocks.append(_cbr(64, 64, 4, 2))
            feat = 64 * (obs // 16) * (obs // 16)
        self.net = nn.Sequential(*blocks, nn.Flatten(), nn.Linear(feat, 128), nn.SiLU(), nn.Linear(128, d))

    def forward_with_feat(self, o):
        """返回 (s, h)：h 是最后投影 Linear 之前的 128 维隐特征（SADL 的 H），s 是物层潜状态（Z）。"""
        h = self.net[:-1](o)
        return self.net[-1](h), h

    def forward(self, o):
        return self.forward_with_feat(o)[0]


class Decoder(nn.Module):
    def __init__(self, d=D, cout=2, obs=32):
        super().__init__()
        k = obs // 16 if obs >= 64 else obs // 8
        self.fc = nn.Linear(d, 64 * k * k)
        layers = []
        if obs >= 64:
            layers += [nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.GroupNorm(4, 64), nn.SiLU()]
            layers += [nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.GroupNorm(4, 32), nn.SiLU()]
        else:
            layers += [nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.GroupNorm(4, 32), nn.SiLU()]
        layers += [nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.GroupNorm(4, 16), nn.SiLU(),
                   nn.ConvTranspose2d(16, cout, 4, 2, 1)]
        self.k = k
        self.net = nn.Sequential(*layers)

    def forward(self, s):
        h = self.fc(s).view(-1, 64, self.k, self.k)
        return torch.sigmoid(self.net(h))


class Predictor(nn.Module):
    """残差式动力学：s' = s + 0.5·g(s, action_scale·a)。

    恒等映射是默认解（低速转移本就接近驻留），网络只需建模"改变量"，
    这样动作通道的信噪比高得多，规划时 CEM/MPPI 才有可用的梯度。
    默认 action_scale=20.0 兼容内建域 u_max=0.08；归一化动作 [-1, 1] 应设为 1.0。
    """

    def __init__(self, d=D, a_dim=2, action_scale=20.0, hidden=192, use_norm=False):
        super().__init__()
        self.a_dim = int(a_dim)
        self.action_scale = float(action_scale)
        if use_norm:
            self.net = nn.Sequential(
                nn.Linear(d + self.a_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                nn.Linear(hidden, d),
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(d + self.a_dim, hidden), nn.SiLU(),
                nn.Linear(hidden, hidden), nn.SiLU(),
                nn.Linear(hidden, d),
            )

    def forward(self, s, a):
        return s + 0.5 * self.net(torch.cat([s, a * self.action_scale], -1))


class FSQ(nn.Module):
    """Finite Scalar Quantization（无码本，STE 直通）+ 规范不变象距离统计。"""

    def __init__(self, d=D, zd=ZD, levels=LEVELS):
        super().__init__()
        self.proj = nn.Linear(d, zd)
        self.levels = levels
        self.half = levels // 2
        # v1.6 规范不变象距离统计（非持久 buffer，兼容旧 ckpt 严格加载）：
        # Tikhonov 阻尼规范化 Σ_gauge^{-1/2} = V diag(1/sqrt(λ_i + γ·λ̄)) V^T，
        # 对 Sim(zd)（任意正交旋转 + 正缩放 + 平移）严格不变且不放大低方差噪声维。
        self.register_buffer("f_mean", torch.zeros(zd), persistent=False)
        self.register_buffer("f_gauge_inv_sqrt", torch.eye(zd), persistent=False)
        self.register_buffer("f_stats_n", torch.zeros(()), persistent=False)

    def forward(self, s):
        v = torch.tanh(self.proj(s)) * self.half            # in (-half, half)
        q = torch.round(v)
        z = q / self.half                                    # in [-1,1]
        z_st = v + (z - v).detach()                          # STE
        return z_st, z

    def quantize(self, s):
        with torch.no_grad():
            v = torch.tanh(self.proj(s)) * self.half
            return torch.round(v) / self.half

    @torch.no_grad()
    def update_form_stats(self, z, momentum=0.99, gamma=1.0):
        """EMA 更新象码均值与 Tikhonov 阻尼规范化逆平方根矩阵。"""
        x = z.detach().float()
        mu = x.mean(0)
        if self.f_stats_n.item() == 0:
            m_use = mu
            xc = x - mu
            cov = (xc.T @ xc) / max(x.shape[0] - 1, 1)
            self._fcov_est = cov.clone()
        else:
            m_use = momentum * self.f_mean + (1 - momentum) * mu
            xc = x - m_use
            cov_b = (xc.T @ xc) / max(x.shape[0] - 1, 1)
            cov = momentum * self._fcov_est + (1 - momentum) * cov_b
            self._fcov_est = cov.clone()
        self.f_mean.copy_(m_use)
        vals, vecs = torch.linalg.eigh(cov)
        lam_bar = vals.clamp_min(0.0).mean().clamp_min(1e-8)
        damped = vals.clamp_min(0.0) + gamma * lam_bar
        self.f_gauge_inv_sqrt.copy_((vecs * damped.rsqrt().unsqueeze(0)) @ vecs.T)
        self.f_stats_n += 1

    def gauge_norm(self, z):
        """把象码映射到 Sim(zd) 规范不变坐标。"""
        return (z - self.f_mean) @ self.f_gauge_inv_sqrt

    def dist_form_gauge(self, z1, z2):
        """规范不变象距离（无量纲，对旋转/缩放/平移严格不变，不放大噪声维）。"""
        return (self.gauge_norm(z1) - self.gauge_norm(z2)).norm(dim=-1)


class SymbolicDynamics(nn.Module):
    """象层转移 Σ：z_{t+1} = Σ(z_t, do)，并支持结构干预 do(z_i=ξ)。

    do 是 33 维符号的 one-hot。动作语义压在象层：物层只吃连续向量，
    象层负责"这个动作在全字母表里是哪一个"，可 do、可搜索、可干预。
    """

    def __init__(self, zd=ZD):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(zd + N_DO, 192), nn.SiLU(),
                                 nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, zd))

    def forward(self, z, do_onehot):
        return self.net(torch.cat([z, do_onehot], -1))

    @torch.no_grad()
    def intervene(self, z, do_onehot, node_idx, value):
        """do(z_node = value)：把某个符号节点的值钉住后再推演。"""
        z2 = z.clone()
        z2[..., node_idx] = value
        out = self.forward(z2, do_onehot)
        out[..., node_idx] = value
        return out


class Lift(nn.Module):
    """象 -> 物 的提升（把离散码解码成潜状态，供度量使用）。"""

    def __init__(self, zd=ZD, d=D):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(zd, 128), nn.SiLU(), nn.Linear(128, d))

    def forward(self, z):
        return self.net(z)


class IDM(nn.Module):
    def __init__(self, zd=ZD):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * zd, 128), nn.SiLU(), nn.Linear(128, N_DO))

    def forward(self, z, z2):
        return self.net(torch.cat([z, z2], -1))


class EdgeHead(nn.Module):
    """关系头：toy 域里 2 物体图退化为"接触边"存在性预测。"""

    def __init__(self, zd=ZD):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(zd, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, z):
        return self.net(z).squeeze(-1)


# ------------------------------------------------------------------ 义层
class _RevGrad(torch.autograd.Function):
    """梯度反转层：正向恒等，反向取负。用于"该丢的信息就丢掉"。"""

    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def revgrad(x, lam=1.0):
    return _RevGrad.apply(x, lam)


class MeaningSpace(nn.Module):
    """义层：等价关系（由 α 张成的子空间）+ 拉回度量 M(g)。

    R_g(s) = α ⊙ (W^T s)，W 正交（义原子基）
    J = ∂R_g/∂s = diag(α) W^T
    M(g) = J^T diag(β) J = Σ_k λ_k w_k w_k^T ，λ_k = α_k² β_k
    """

    def __init__(self, d=D, n_atom=N_ATOM, rho=2.0, clip=True, metric="learned"):
        super().__init__()
        # metric="white"：v1.5.0 硬白化 (z-μ)Σ^{-1/2}（eps_ratio=1e-3，会放大低方差噪声维）；
        # metric="gauge"：v1.6 Tikhonov 阻尼规范化 (z-μ)(Σ + γ·λ̄·I)^{-1/2}（γ=1.0），
        #   同样对 Sim(D)（正交旋转 + 正缩放 + 平移）严格不变，但绝不放大低方差噪声维。
        # 注意：统计用非持久 buffer，旧 checkpoint strict 加载不受影响。
        self.metric = metric
        self.register_buffer("z_mean", torch.zeros(d), persistent=False)
        self.register_buffer("z_inv_sqrt", torch.eye(d), persistent=False)
        self.register_buffer("z_gauge_inv_sqrt", torch.eye(d), persistent=False)
        self.register_buffer("z_stats_n", torch.zeros(()), persistent=False)
        self.w_raw = nn.Parameter(torch.randn(d, n_atom) * 0.1)
        self.alpha_net = nn.Sequential(nn.Linear(d + 4, 64), nn.SiLU(), nn.Linear(64, n_atom))
        self.beta_raw = nn.Parameter(torch.zeros(n_atom))
        self.suff = nn.Linear(n_atom, 4)     # 任务充分性探针：从义坐标读回物理量
        self.adv = nn.Linear(n_atom, 2)      # 反探针：读回"不该被约束"的推动者位置（梯度反转）
        self.rho = rho
        self.clip = clip
        self.n_atom = n_atom

    def atoms(self):
        q, r = torch.linalg.qr(self.w_raw)
        return q * torch.sign(torch.diagonal(r)).unsqueeze(0)

    @torch.no_grad()
    def update_stats(self, s, momentum=0.99, eps_ratio=1e-3, gauge_gamma=1.0):
        """EMA 更新潜特征均值、硬白化逆平方根与 Tikhonov 阻尼规范化逆平方根。"""
        x = s.detach().float()
        mu = x.mean(0)
        if self.z_stats_n.item() == 0:
            m_use = mu
            xc = x - mu
            cov = (xc.T @ xc) / max(x.shape[0] - 1, 1)
            self._cov_est = cov.clone()
        else:
            m_use = momentum * self.z_mean + (1 - momentum) * mu
            xc = x - m_use
            cov_b = (xc.T @ xc) / max(x.shape[0] - 1, 1)
            cov = momentum * self._cov_est + (1 - momentum) * cov_b
            self._cov_est = cov.clone()
        self.z_mean.copy_(m_use)
        vals, vecs = torch.linalg.eigh(cov)
        vals_pos = vals.clamp_min(0.0)
        lam_bar = vals_pos.mean().clamp_min(1e-8)
        vals_white = vals_pos.clamp_min(eps_ratio * lam_bar)
        self.z_inv_sqrt.copy_((vecs * vals_white.rsqrt().unsqueeze(0)) @ vecs.T)
        vals_gauge = vals_pos + gauge_gamma * lam_bar
        self.z_gauge_inv_sqrt.copy_((vecs * vals_gauge.rsqrt().unsqueeze(0)) @ vecs.T)
        self.z_stats_n += 1

    def whiten(self, z):
        return (z - self.z_mean) @ self.z_inv_sqrt

    def gauge_norm(self, z):
        """Tikhonov 阻尼规范不变坐标（严格 Sim(D) 不变，不放大噪声维）。"""
        return (z - self.z_mean) @ self.z_gauge_inv_sqrt

    def alpha(self, s, goal_feat, tau=1.0):
        return F.softmax(self.alpha_net(torch.cat([s, goal_feat], -1)) / tau, -1)

    def readout(self, s, alpha):
        metric = getattr(self, "metric", "learned")
        if metric == "white":
            x = self.whiten(s)
        elif metric == "gauge":
            x = self.gauge_norm(s)
        else:
            x = s
        return alpha * (x @ self.atoms())

    def eigenvalues(self, alpha):
        beta = F.softplus(self.beta_raw) + 1e-3
        lam = (alpha ** 2) * beta
        lam = lam / lam.sum(-1, keepdim=True)          # 固定迹 tr M = 1
        if self.clip:                                   # 各向异性上界 λmax/λmin ≤ ρ
            lo = 1.0 / (self.n_atom * self.rho)
            hi = self.rho / self.n_atom
            lam = lam.clamp(lo, hi)
            lam = lam / lam.sum(-1, keepdim=True)
        return lam

    def dist(self, z, z2, alpha):
        """义尺度距离 d_g。z, z2: (B,D)；alpha: (B,K)。

        metric="learned"：dz = (z-z2) @ W；
        metric="white"  ：dz = (whiten(z)-whiten(z2)) @ W（v1.5.0 硬白化，会放大噪声）；
        metric="gauge"  ：dz = (gauge_norm(z)-gauge_norm(z2)) @ W（v1.6 Tikhonov 阻尼规范不变）。
        """
        w = self.atoms()                                # (D,K)
        lam = self.eigenvalues(alpha)                   # (B,K)
        metric = getattr(self, "metric", "learned")
        if metric == "white":
            dz = self.whiten(z) - self.whiten(z2)
        elif metric == "gauge":
            dz = self.gauge_norm(z) - self.gauge_norm(z2)
        else:
            dz = z - z2
        dz = dz @ w                                     # (B,K) 义坐标差
        return ((dz ** 2) * lam).sum(-1).clamp_min(0).sqrt()

    def dist_euclid_white(self, z, z2):
        """硬白化欧氏距离（诊断用：无义原子/无 α 加权）。"""
        dz = self.whiten(z) - self.whiten(z2)
        return dz.norm(dim=1)

    def dist_euclid_gauge(self, z, z2):
        """Tikhonov 阻尼规范不变欧氏距离（严格 Sim(D) 不变，不放大噪声维）。"""
        dz = self.gauge_norm(z) - self.gauge_norm(z2)
        return dz.norm(dim=1)

    def spectrum_entropy(self, alpha):
        lam = self.eigenvalues(alpha)
        p = lam / lam.sum(-1, keepdim=True)
        h = -(p * (p + 1e-8).log()).sum(-1)
        return h / math.log(self.n_atom)


# ------------------------------------------------------------------ 总装
class FactorHeads(nn.Module):
    """F1：把潜空间分成两半，各自只允许编码一个物理量。

    前半 h = D//2 负责推动者 p_a，后半负责方块 p_b；
    交叉探针（xa 用后半读 p_a、xb 用前半读 p_b）经梯度反转压制，
    于是"另一方"的信息在各自子空间里不可线性读出。κ6 就用交叉探针的 R² 度量。
    """

    def __init__(self, d=D):
        super().__init__()
        h = d // 2
        self.h = h
        self.pa = nn.Linear(h, 2)
        self.pb = nn.Linear(d - h, 2)
        self.xa = nn.Linear(d - h, 2)
        self.xb = nn.Linear(h, 2)

    def split(self, s):
        return s[:, :self.h], s[:, self.h:]

    def own(self, s):
        a, b = self.split(s)
        return self.pa(a), self.pb(b)

    def cross(self, s):
        a, b = self.split(s)
        return self.xa(revgrad(b, 1.0)), self.xb(revgrad(a, 1.0))


class ContactHead(nn.Module):
    """F2：象层的"接触节点"。预测下一步方块是否被真正推动（pushed）。"""

    def __init__(self, d=D):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, s):
        return self.net(s).squeeze(-1)


class WXYJEPA(nn.Module):
    def __init__(self, clip_metric=True, cin=2, obs=32, a_dim=2, with_intent=False,
                 with_roll=False, roll_k=4, roll_chunk=4, metric="learned", n_ens=1,
                 with_causal_self=False, with_cont_act=False,
                 backbone="cnn", with_temporal=False, with_quasimetric=False,
                 with_value_head=False, proposal_head="none",
                 d=D, action_scale=20.0, pred_hidden=192, pred_norm=False,
                 gmm_modes=4, gmm_hidden=128):
        self.cin, self.obs, self.a_dim = cin, obs, int(a_dim)
        self.d = int(d)
        self.action_scale = float(action_scale)
        self.n_ens = int(n_ens)
        self.backbone_name = str(backbone)
        self.proposal_head_name = str(proposal_head)
        super().__init__()
        if self.backbone_name == "cnn":
            self.enc = Encoder(d=self.d, cin=cin, obs=obs)
            self.enc_t = Encoder(d=self.d, cin=cin, obs=obs)
        else:
            from .backbones import build_backbone  # circular-dep avoidance (backbones imports Encoder)
            self.enc = build_backbone(self.backbone_name, cin=cin, obs=obs, out_dim=self.d)
            self.enc_t = build_backbone(self.backbone_name, cin=cin, obs=obs, out_dim=self.d)
        self.enc_t.load_state_dict(self.enc.state_dict())
        for p in self.enc_t.parameters():
            p.requires_grad_(False)
        self.pred = Predictor(
            d=self.d, a_dim=self.a_dim, action_scale=self.action_scale,
            hidden=pred_hidden, use_norm=pred_norm,
        )
        # 多预测器集成（n_ens > 1 时启用，实现“义可失败”认知不确定性；默认不建以兼容旧 ckpt）
        if self.n_ens > 1:
            self.pred_ens = nn.ModuleList([
                Predictor(
                    d=self.d, a_dim=self.a_dim, action_scale=self.action_scale,
                    hidden=pred_hidden, use_norm=pred_norm,
                )
                for _ in range(self.n_ens - 1)
            ])
        else:
            self.pred_ens = None
        # 纯自监督本体逆动力学头：(s_t, s_{t+1}) -> 连续动作 a_t（零真值状态监督，默认不建兼容旧 ckpt）
        if with_causal_self:
            self.act_idm = nn.Sequential(
                nn.Linear(self.d * 2, 128), nn.SiLU(), nn.Linear(128, self.a_dim)
            )
        else:
            self.act_idm = None
        self.dec = Decoder(d=self.d, cout=cin, obs=obs)
        self.readout = nn.Sequential(nn.Linear(self.d, 128), nn.SiLU(), nn.Linear(128, 4))
        self.fsq = FSQ(d=self.d)
        self.sigma = SymbolicDynamics()
        self.lift = Lift(d=self.d)
        self.idm = IDM()
        self.edge = EdgeHead()
        self.meaning = MeaningSpace(d=self.d, clip=clip_metric, metric=metric)
        self.factor = FactorHeads(d=self.d)
        self.contact_head = ContactHead(d=self.d)
        # 纯观测无特权目标特征投影：把潜空间目标差 (s_g - s) 投影到 4 维供 alpha_net 使用
        self.goal_proj = nn.Linear(self.d, 4)
        # INTACT 意图头 G_η（共享 local/goal 的 action-law 算子）。默认不建，
        # 保持 v1.2 旧 checkpoint（无 intent.* 键）严格加载兼容。
        if with_intent:
            from .intent import IntentActor
            self.intent = IntentActor(d=self.d, n_do=N_DO)
        else:
            self.intent = None
        # v1.6 连续动作头（替代 33 符号离散字母表，消除 ≈11° 量化误差；默认不建兼容旧 ckpt）
        if with_cont_act:
            from .intent import ContinuousActionHead
            self.cont_act = ContinuousActionHead(d=self.d, a_dim=self.a_dim)
        else:
            self.cont_act = None
        # Roll-JEPA 组件：时间分解循环预测器 + 双端共享动作块头（默认不建，旧 ckpt 兼容）
        if with_roll:
            from .roll import RolloutPredictor, RollActionPolicy
            self.roll = RolloutPredictor(d=self.d, a_dim=self.a_dim, k=roll_k)
            self.policy = RollActionPolicy(d=self.d, goal_dim=4, a_dim=self.a_dim, chunk=roll_chunk)
        else:
            self.roll = None
            self.policy = None
        # v2.1 JEPA 生态扩展组件（默认全部关闭，100% 兼容旧 checkpoint）
        if with_temporal:
            from .temporal import CausalTemporalPredictor
            self.temporal_pred = CausalTemporalPredictor(z_dim=self.d, a_dim=self.a_dim)
        else:
            self.temporal_pred = None
        if with_quasimetric:
            from .quasimetric import QuasimetricMeaning
            self.quasimetric = QuasimetricMeaning(z_dim=self.d)
        else:
            self.quasimetric = None
        if with_value_head:
            from .quasimetric import GoalValueHead
            self.value_head = GoalValueHead(z_dim=self.d)
        else:
            self.value_head = None
        if self.proposal_head_name == "gmm":
            from .proposals import GMMActionHead
            self.proposal = GMMActionHead(
                z_dim=self.d, a_dim=self.a_dim, n_modes=gmm_modes, hidden_dim=gmm_hidden
            )
        elif self.proposal_head_name == "flow":
            from .proposals import FlowMatchingActionHead
            self.proposal = FlowMatchingActionHead(z_dim=self.d, a_dim=self.a_dim)
        else:
            self.proposal = None
        # 规划期属性持久化到 checkpoint（strict=False 兼容旧 ckpt）
        self.register_buffer("_use_contact_cost", torch.tensor(0, dtype=torch.uint8))
        self.register_buffer("_contact_w", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("_no_priv_goal", torch.tensor(0, dtype=torch.uint8))
        self.register_buffer("_no_priv_state", torch.tensor(0, dtype=torch.uint8))

    @property
    def use_contact_cost(self):
        return bool(self._use_contact_cost.item())

    @use_contact_cost.setter
    def use_contact_cost(self, val):
        self._use_contact_cost.fill_(1 if val else 0)

    @property
    def contact_w(self):
        return float(self._contact_w.item())

    @contact_w.setter
    def contact_w(self, val):
        self._contact_w.fill_(float(val))

    @property
    def no_priv_goal(self):
        return bool(self._no_priv_goal.item())

    @no_priv_goal.setter
    def no_priv_goal(self, val):
        self._no_priv_goal.fill_(1 if val else 0)

    @property
    def no_priv_state(self):
        return bool(self._no_priv_state.item())

    @no_priv_state.setter
    def no_priv_state(self, val):
        self._no_priv_state.fill_(1 if val else 0)

    @torch.no_grad()
    def ema_update(self, m=0.99):
        for a, b in zip(self.enc_t.parameters(), self.enc.parameters()):
            a.mul_(m).add_(b.detach(), alpha=1 - m)

    def encode(self, o, target=False):
        return (self.enc_t if target else self.enc)(o)

    def goal_feat(self, state, goal, latent=None, goal_latent=None):
        """义条件输入：
        - 默认：[goal, state[:,2:4] - goal]（特权真值方块位置）
        - no_priv_goal=True：[goal, readout(latent)[:,2:4] - goal]
        - no_priv_state=True：goal_proj(goal_latent - latent)（纯潜空间，零物理坐标输入）
        """
        if self.no_priv_state and latent is not None and goal_latent is not None:
            return self.goal_proj(goal_latent.detach() - latent.detach())
        if self.no_priv_goal and latent is not None:
            pb = self.readout(latent.detach())[:, 2:4]
        else:
            pb = state[:, 2:4]
        return torch.cat([goal, pb - goal], -1)

    def predict_ensemble(self, s, a):
        """返回多预测器集成输出 (M, B, D)，第 0 个为主预测器 self.pred。"""
        preds = [self.pred(s, a)]
        if self.pred_ens is not None:
            for p_net in self.pred_ens:
                preds.append(p_net(s, a))
        return torch.stack(preds, dim=0)

    @torch.no_grad()
    def assess_uncertainty(self, o, s, s_g, alpha, A, do_idx=None, og=None):
        """三源不确定性与可失败诊断（单步候选集，s:(1,D), A:(K,2)）。

        返回 dict:
          u_matter     : 物层当前帧自重建相对残差 ||dec(s) - o|| / (||o|| + 1e-6)
          u_goal_matter: 物层目标帧自重建相对残差 ||dec(s_g) - og|| / (||og|| + 1e-6)（不可行目标检测）
          u_form       : 象-物对易子分歧 ||pred(s,a) - lift(sigma(fsq(s),do))|| / (||s|| + 1e-6)
          u_ens        : 义层集成预测在 d_g 上的绝对标准差（避免 OOD 时分母 d_mean 膨胀掩盖分歧）
          u_ens_min    : 最优候选动作的集成 d_g 绝对标准差
          u_total      : 综合风险分（供弃权/不可行目标判定使用）
        """
        o_hat = self.dec(s)
        u_matter = float(torch.norm((o_hat - o).flatten(1), dim=1) /
                         (torch.norm(o.flatten(1), dim=1) + 1e-6))
        if og is not None:
            og_hat = self.dec(s_g)
            u_goal_matter = float(torch.norm((og_hat - og).flatten(1), dim=1) /
                                  (torch.norm(og.flatten(1), dim=1) + 1e-6))
        else:
            u_goal_matter = 0.0
        k = A.shape[0]
        s_exp = s.expand(k, -1)
        sg_exp = s_g.expand(k, -1)
        al_exp = alpha.expand(k, -1)
        ens_p = self.predict_ensemble(s_exp, A)                  # (M, K, D)
        d_all = torch.stack([self.meaning.dist(ens_p[i], sg_exp, al_exp)
                             for i in range(ens_p.shape[0])], dim=0)  # (M, K)
        if ens_p.shape[0] > 1:
            d_std = d_all.std(dim=0, unbiased=False)             # (K,)
            best_i = int(d_all[0].argmin())
            u_ens = float(d_std.mean())
            u_ens_min = float(d_std[best_i])
        else:
            u_ens = 0.0
            u_ens_min = 0.0
        if do_idx is not None:
            z0 = self.fsq.quantize(s).expand(k, -1)
            s_lift = self.lift(self.sigma(z0, do_onehot(do_idx)))
            u_form = float((torch.norm(ens_p[0] - s_lift, dim=1) /
                            (torch.norm(s_exp, dim=1) + 1e-6)).mean())
        else:
            u_form = 0.0
        u_total = u_matter + u_goal_matter + u_form + 2.0 * u_ens
        return dict(u_matter=u_matter, u_goal_matter=u_goal_matter, u_form=u_form,
                    u_ens=u_ens, u_ens_min=u_ens_min, u_total=u_total)


def do_onehot(idx):
    return F.one_hot(idx.long(), N_DO).float()


def vicreg(s, std_w=1.0, cov_w=0.04, eps=1e-4):
    s = s - s.mean(0)
    std = (s.var(0) + eps).sqrt()
    loss_var = F.relu(1.0 - std).mean()
    n, d = s.shape
    cov = (s.T @ s) / (n - 1)
    off = cov - torch.diag(torch.diagonal(cov))
    loss_cov = (off ** 2).sum() / d
    return std_w * loss_var + cov_w * loss_cov


def metric_weighted_mse(dz, alpha, meaning):
    w = meaning.atoms()
    lam = meaning.eigenvalues(alpha)
    proj = dz @ w
    return ((proj ** 2) * lam).sum(-1).mean()
