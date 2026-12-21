"""SADL 供需正则（Canonical Capacity Matching，reference_excitation_free_energy 模式）。

逐式移植自官方 zju3dv/SADL：
  src/model/collapse_study/regularizers.py :: CanonicalCapacityMatching

把官方变量映射到本原型（零新增可学习参数，不改主干结构）：

  H      = 编码器投影前的隐特征 h（128 维，Encoder.forward_with_feat）
  Z      = 物层潜状态 s = enc(o)（64 维，即官方 "projected latents"）
  D(Z)   = 现有需求正则 vicreg(s)（S1/S4 基座损失里本来就有的那一项）
  D(0)   = 全零 batch 上的 D（vicreg 对零输入 = relu(1-0.01) = 0.99，有限正）

  q_reg  = clip(1 − D(Z)/D(0), 0, 1)                     外需（输出正则满足度，detach）
  q_exc  = F_exc(sg(Z))                                   实现端激发容量（detach）
  q      = exp(0.5·log(q_reg+eps) + 0.5·log(q_exc+eps))   目标健康度（α=0.5，detach）
  k_exc  = F_exc(H)                                       上游激发容量（对 H 可导）
  k_tr   = F_tr(H, sg(Z))                                 正则化 CCA 规范容量（对 H 可导）
  k      = min(k_exc, k_tr)                               最小割供给
  S      = [ log(q+eps) − log(k+eps) ]_+²                 k ≥ q 时严格为 0
  L      = L_task + λ_D·D(Z) + λ_S·S

官方默认超参：snr=9.0, ridge=1e-3, eps=1e-6, demand_alpha=0.5。
统计全部在 FP32、关闭 autocast 下按 batch（总体分母 N）计算。

归一化与官方代码逐字一致：F_exc 分母 = d·log(1+snr)，F_tr 分母 = rank·log(1+snr)
（rank = min(d_H, d_Z)）。注：论文写法 m=min(d,N−1) 在 N−1≥d 时与代码等价；当 N<d 时
按 min(d,N−1) 归一会在 clip 处饱和成 1、丢掉区分度，因此以官方代码为准。
"""
import math

import torch
import torch.nn.functional as F


def _flat(x):
    return x.reshape(-1, x.shape[-1]).float()


def excitation_capacity(x, snr=9.0, eps=1e-6):
    """F_exc：相对激发容量（以总非中心能量归一）。返回 (capacity, centered_energy_fraction)。"""
    if snr <= 0 or eps <= 0:
        raise ValueError("Invalid relative-excitation capacity parameters")
    with torch.autocast(device_type=x.device.type, enabled=False):
        flat = _flat(x)
        n, d = flat.shape
        if n < 2:
            raise ValueError("Relative-excitation capacity requires at least two samples")
        centered = flat - flat.mean(dim=0, keepdim=True)
        covariance = centered.T @ centered / float(n)
        total_energy = flat.square().mean().clamp_min(eps)
        relative_covariance = covariance / total_energy
        eye = torch.eye(d, device=flat.device, dtype=torch.float32)
        sign, logdet = torch.linalg.slogdet(eye + snr * relative_covariance)
        maximum = d * math.log1p(snr)
        capacity = (logdet / maximum).clamp(0.0, 1.0)
        centered_energy_fraction = (covariance.diagonal().mean() / total_energy).clamp(0.0, 1.0)
    return capacity, centered_energy_fraction


def canonical_capacity(h_cls, projected_latents, ridge=1e-3, snr=9.0, eps=1e-6):
    """F_tr：sample-aligned h→z 通道的有限信噪比规范容量（正则化 CCA）。

    梯度只走 h_cls；调用方须把 projected_latents detach（官方：sg(Z)）。
    """
    if not 0 < ridge < 1 or snr <= 0 or eps <= 0:
        raise ValueError("Invalid canonical-capacity parameters")
    with torch.autocast(device_type=h_cls.device.type, enabled=False):
        h = _flat(h_cls)
        z = _flat(projected_latents).detach()
        if h.shape[0] != z.shape[0]:
            raise ValueError("Canonical capacity requires aligned h/z samples")
        n = h.size(0)
        if n < 2:
            raise ValueError("Canonical capacity requires at least two samples")
        h = h - h.mean(dim=0, keepdim=True)
        z = z - z.mean(dim=0, keepdim=True)
        covariance_h = h.T @ h / float(n)
        covariance_z = z.T @ z / float(n)
        covariance_hz = h.T @ z / float(n)
        # 相对 ridge 的尺度必须参与 autograd（detach 会引入虚假的径向梯度）。
        scale_h = covariance_h.diagonal().mean().clamp_min(eps)
        scale_z = covariance_z.diagonal().mean().clamp_min(eps)
        eye_h = torch.eye(h.size(1), device=h.device, dtype=h.dtype)
        eye_z = torch.eye(z.size(1), device=z.device, dtype=z.dtype)
        chol_h = torch.linalg.cholesky(covariance_h + ridge * scale_h * eye_h)
        chol_z = torch.linalg.cholesky(covariance_z + ridge * scale_z * eye_z)
        left = torch.linalg.solve_triangular(chol_h, covariance_hz, upper=False)
        canonical = torch.linalg.solve_triangular(chol_z, left.T, upper=False).T
        if canonical.size(0) <= canonical.size(1):
            gram = canonical @ canonical.T
        else:
            gram = canonical.T @ canonical
        rank = gram.size(0)
        eye = torch.eye(rank, device=gram.device, dtype=gram.dtype)
        sign, logdet = torch.linalg.slogdet(eye + snr * gram)
        maximum = rank * math.log1p(snr)
        fraction = (logdet / maximum).clamp(0.0, 1.0)
    return fraction


def sadl_bridge(h_cls, projected_latents, demand_fn, snr=9.0, ridge=1e-3,
                eps=1e-6, demand_alpha=0.5):
    """SADL 供需桥 S = [log(q+eps) − log(k+eps)]_+²。

    参数
    ----
    h_cls            : (N, d_H) 或 (T, B, d_H)，编码器投影前的隐特征 H（保留梯度）
    projected_latents: (N, d_Z) 或 (T, B, d_Z)，投影后的端点 Z（内部做 sg）
    demand_fn        : 非负标量函数 D(Z)；官方默认 SIGReg，本原型用基座里的 vicreg

    返回 dict：loss = S（未乘 λ_S），以及全部诊断量（都 detach）。
    """
    with torch.autocast(device_type=projected_latents.device.type, enabled=False):
        z = projected_latents.float()
        with torch.no_grad():
            d_z = demand_fn(z).float()
            d0 = demand_fn(torch.zeros_like(z)).float()
            if not torch.isfinite(d0) or d0 <= eps:
                raise ValueError(f"demand regularizer must have finite positive D(0), got {d0.item():.6g}")
            output_free_energy = d_z / d0                  # D(Z)/D(0)
            external_demand = (1.0 - output_free_energy).clamp(0.0, 1.0)
            q_exc, z_cef = excitation_capacity(z, snr=snr, eps=eps)
            # 平滑版几何平均：q = sqrt(q_reg · q_exc)（α=0.5）
            q = torch.exp(0.5 * torch.log(external_demand + eps)
                          + 0.5 * torch.log(q_exc + eps)).clamp(0.0, 1.0)

        k_exc, h_cef = excitation_capacity(h_cls, snr=snr, eps=eps)
        k_tr = canonical_capacity(h_cls, z, ridge=ridge, snr=snr, eps=eps)
        k = torch.minimum(k_exc, k_tr)
        log_gap = torch.log(q + eps) - torch.log(k + eps)   # κ_SD（有符号）
        gap = F.relu(log_gap)
        loss = gap.square()
    return {
        "loss": loss,
        "kappa_SD": log_gap.detach(),          # 有符号：>0 供给不足，≤0 供给富余
        "q": q, "k": k.detach(), "k_exc": k_exc.detach(), "k_tr": k_tr.detach(),
        "q_reg": external_demand, "q_exc": q_exc, "d_over_d0": output_free_energy,
        "h_cef": h_cef.detach(), "z_cef": z_cef,
    }