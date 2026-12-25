"""ALOHA v9: 冻结 DINOv2-Small-reg4 空间关键点骨干 (dinov2_s_spatial) + 跨物体颜色/光照泛化 + 在线适应联动。

核心设计：
1. 骨干使用完全冻结的 `vit_small_patch14_reg4_dinov2.lvd142m` (22.06M) + 轻量可训练 3x3 空间细化卷积 +
   48 关键点 SpatialSoftmax (~0.55M)，通过 `extract_dino_features` / `forward_from_features` 离线预提取
   双视图特征（Clean 原始图 + 通用随机色相旋转/曝光增广图，零测试域泄露），18,000 步 MPS 训练仅需 ~3 分钟；
2. 评测覆盖：
   - Clean 标准集 (50 eps, seeds 1000..1049) 与未见过集 (30 eps, seeds 2000..2029) + CPU 推理 P50 延迟；
   - `new_object`（紫蓝新方块 + 冷光，与 v6/v8 同种子 `2000..2029` 严格对照）；
   - `new_object_green`（翠绿新方块，验证对任意新物体颜色的零样本泛化）；
   - `new_lighting`（傍晚暗暖色温 + 传感器噪声）：对比 Zero-Shot 与 1 轮无标注 Online Adaptation 联动效果。
"""

import argparse
import copy
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import gym_aloha  # noqa: F401
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.bench_gym_aloha_v6_pretrained import (
    ACT_DIM,
    CROP_H,
    CROP_W,
    AlohaPretrainedSampler,
    ProprioFusion,
    _ema_update,
    _preprocess_hi,
    _score_with_wxy_ensemble,
    load_lerobot_aloha_hi,
)
from scripts.bench_gym_aloha_v8_online_adapt import (
    _compute_self_supervised_progress,
    _score_online_wxy,
    apply_domain_shift as _apply_v8_shift,
)
from wxyjepa import (
    FrozenDINOv2SpatialBackbone,
    OnlineInputStatAligner,
    OnlineWorldModelAdapter,
    TemporalFlowActionHead,
    WXYJEPA,
    filter_in_manifold,
    sigreg_isotropic_loss,
)
from wxyjepa.model import vicreg


def apply_v9_domain_shift(img_u8: np.ndarray, domain: str, rng: np.random.Generator) -> np.ndarray:
    """在 v8 域偏移基础上额外增加 `new_object_green`（翠绿新物体）验证任意新颜色泛化。"""
    if domain == "new_object_green":
        img = img_u8.astype(np.float32) / 255.0
        r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        cube_mask = (r > 0.45) & (r - g > 0.16) & (r - b > 0.16)
        out = img.copy()
        out[cube_mask, 0] = g[cube_mask] * 0.70 + 0.05
        out[cube_mask, 1] = np.clip(r[cube_mask] * 0.92, 0.0, 1.0)
        out[cube_mask, 2] = b[cube_mask] * 0.75 + 0.10
        return (out * 255.0).round().astype(np.uint8)
    return _apply_v8_shift(img_u8, domain, rng)


def _hue_rotate_batch(x: torch.Tensor, angle_rad: float, gain: float, bias: float) -> torch.Tensor:
    """通用 RGB 色相旋转（Rodrigues 绕 [1,1,1] 轴）+ 亮度增益，零测试域特定假设。"""
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    k = 1.0 / 3.0
    sq = math.sqrt(k)
    m = torch.tensor(
        [
            [cos_a + (1 - cos_a) * k, k * (1 - cos_a) - sq * sin_a, k * (1 - cos_a) + sq * sin_a],
            [k * (1 - cos_a) + sq * sin_a, cos_a + k * (1 - cos_a), k * (1 - cos_a) - sq * sin_a],
            [k * (1 - cos_a) - sq * sin_a, k * (1 - cos_a) + sq * sin_a, cos_a + k * (1 - cos_a)],
        ],
        dtype=x.dtype,
        device=x.device,
    )
    # x: (B, 3, H, W)
    y = torch.einsum("ij,bjhw->bihw", m, x)
    return (y * gain + bias).clamp_(0.0, 1.0)


@torch.no_grad()
def extract_or_load_dino_cache(
    dino_enc: FrozenDINOv2SpatialBackbone,
    sampler: AlohaPretrainedSampler,
    device: torch.device,
    cache_path: str = "/tmp/wxy_aloha_data/dinov2_s_reg4_v9_cache.pt",
    batch_size: int = 128,
    include_noise_view: bool = False,
) -> Dict[str, torch.Tensor]:
    """用冻结 DINOv2 预提取 Clean / 通用色相旋转 / 可选通用传感器噪声+曝光视图特征（fp16 缓存）。"""
    cache: Optional[Dict[str, torch.Tensor]] = None
    if os.path.exists(cache_path):
        t0 = time.perf_counter()
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        print(f"[cache] loaded DINOv2 features from {cache_path} in {time.perf_counter()-t0:.1f}s", flush=True)
        if (not include_noise_view) or ("cls_noise" in cache and "patch_noise" in cache):
            return cache

    t0 = time.perf_counter()
    dino_enc = dino_enc.to(device).eval()
    frames = sampler.frames
    n = len(frames)
    cy, cx = sampler.cy, sampler.cx
    ep_idx = sampler.ep_idx
    rng = np.random.default_rng(42)

    n_eps = int(ep_idx.max()) + 1
    ep_angles = rng.uniform(0.6, 2.0 * math.pi - 0.6, size=n_eps)
    ep_gains = rng.uniform(0.82, 1.15, size=n_eps)
    ep_biases = rng.uniform(-0.04, 0.04, size=n_eps)

    # 通用物理相机噪声 + 随机曝光/色温视图参数（每条示教随机，零测试域泄露）
    rng_n = np.random.default_rng(2026)
    ep_n_gain = rng_n.uniform(0.62, 1.18, size=(n_eps, 3)).astype(np.float32)
    ep_n_bias = rng_n.uniform(-0.05, 0.05, size=(n_eps, 3)).astype(np.float32)
    ep_n_sigma = rng_n.uniform(0.010, 0.035, size=n_eps).astype(np.float32)

    need_base = cache is None
    cls_clean, patch_clean, cls_aug, patch_aug = [], [], [], []
    cls_noise, patch_noise = [], []

    for i0 in range(0, n, batch_size):
        i1 = min(n, i0 + batch_size)
        crop = np.array(frames[i0:i1, cy : cy + CROP_H, cx : cx + CROP_W], copy=True)
        x = torch.from_numpy(crop).permute(0, 3, 1, 2).float().div_(255.0).to(device)
        ep_id = int(ep_idx[i0])

        if need_base:
            c0, p0 = dino_enc.extract_dino_features(x)
            cls_clean.append(c0.half().cpu())
            patch_clean.append(p0.half().cpu())

            x_aug = _hue_rotate_batch(x, float(ep_angles[ep_id]), float(ep_gains[ep_id]), float(ep_biases[ep_id]))
            c1, p1 = dino_enc.extract_dino_features(x_aug)
            cls_aug.append(c1.half().cpu())
            patch_aug.append(p1.half().cpu())

        if include_noise_view:
            g_t = torch.from_numpy(ep_n_gain[ep_id]).to(device).view(1, 3, 1, 1)
            b_t = torch.from_numpy(ep_n_bias[ep_id]).to(device).view(1, 3, 1, 1)
            sig = float(ep_n_sigma[ep_id])
            x_noisy = (x * g_t + b_t + sig * torch.randn_like(x)).clamp_(0.0, 1.0)
            c2, p2 = dino_enc.extract_dino_features(x_noisy)
            cls_noise.append(c2.half().cpu())
            patch_noise.append(p2.half().cpu())

        if (i0 // batch_size + 1) % 40 == 0 or i1 == n:
            print(f"  [dino-extract] {i1}/{n} frames ({time.perf_counter()-t0:.1f}s)", flush=True)

    if cache is None:
        cache = {
            "cls_clean": torch.cat(cls_clean, dim=0),
            "patch_clean": torch.cat(patch_clean, dim=0),
            "cls_aug": torch.cat(cls_aug, dim=0),
            "patch_aug": torch.cat(patch_aug, dim=0),
        }
    if include_noise_view:
        cache["cls_noise"] = torch.cat(cls_noise, dim=0)
        cache["patch_noise"] = torch.cat(patch_noise, dim=0)
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    torch.save(cache, cache_path)
    print(f"[cache] saved {cache_path} in {time.perf_counter()-t0:.1f}s", flush=True)
    return cache


def _safe_ema_update(ema_mod: nn.Module, cur_mod: nn.Module, decay: float = 0.995) -> None:
    """防指针别名安全 EMA：跳过共享同一底层存储的冻结主干参数。"""
    with torch.no_grad():
        for p_e, p_c in zip(ema_mod.parameters(), cur_mod.parameters()):
            if p_e.data_ptr() == p_c.data_ptr():
                continue
            p_e.mul_(decay).add_(p_c.detach(), alpha=1.0 - decay)
        for b_e, b_c in zip(ema_mod.buffers(), cur_mod.buffers()):
            if b_e.data_ptr() == b_c.data_ptr():
                continue
            b_e.copy_(b_c)


def _strip_frozen_dino_keys(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """剥离冻结 DINOv2 主干权重键，保证加载时始终使用原生预训练主干。"""
    return {k: v for k, v in sd.items() if "enc.backbone." not in k and "enc_t.backbone." not in k}


def _build_dino_models(chunk: int, latent_d: int, n_ens: int, device: torch.device, pretrained: bool = True):
    a_dim = chunk * ACT_DIM
    m = WXYJEPA(
        cin=3,
        obs=CROP_H,
        a_dim=a_dim,
        d=latent_d,
        metric="gauge",
        backbone="cnn",
        n_ens=n_ens,
        action_scale=1.0,
        pred_hidden=256,
        pred_norm=True,
        with_causal_self=True,
        with_cont_act=False,
        with_quasimetric=True,
        with_value_head=True,
        proposal_head="gmm",
        gmm_modes=4,
        gmm_hidden=512,
    )
    m.enc = FrozenDINOv2SpatialBackbone(
        cin=3,
        obs=CROP_H,
        out_dim=latent_d,
        pretrained=pretrained,
        num_kp=48,
        adapt_ch=192,
    )
    # 共享只读冻结 DINOv2 主干，避免内存中重复拷贝 22M 冻结权重；仅独立 deepcopy 轻量空间解码头作为 EMA
    m.enc_t = copy.deepcopy(m.enc)
    m.enc_t.backbone = m.enc.backbone
    for p in m.enc_t.parameters():
        p.requires_grad_(False)
    m.backbone_name = "dinov2_s_spatial"
    m.no_priv_state = True
    m = m.to(device)

    fusion = ProprioFusion(in_dim=ACT_DIM * 2, d=latent_d).to(device)
    flow_head = TemporalFlowActionHead(
        z_dim=latent_d,
        chunk=chunk,
        act_dim=ACT_DIM,
        channels=160,
        cond_dim=256,
        time_dim=64,
        use_goal=False,
    ).to(device)
    return m, fusion, flow_head


def train_aloha_v9_dinov2(
    sampler: AlohaPretrainedSampler,
    cache: Dict[str, torch.Tensor],
    *,
    device: torch.device,
    steps: int = 18000,
    bs: int = 64,
    lr: float = 4e-4,
    warmup_steps: int = 800,
    latent_d: int = 192,
    n_ens: int = 3,
    aug_prob: float = 0.5,
    inv_weight: float = 0.0,
    init_ckpt: Optional[str] = None,
    seed: int = 0,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m, fusion, flow_head = _build_dino_models(sampler.chunk, latent_d, n_ens, device, pretrained=True)
    if init_ckpt and os.path.exists(init_ckpt):
        ck0 = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        m.load_state_dict(_strip_frozen_dino_keys(ck0["m"]), strict=False)
        fusion.load_state_dict(ck0["fusion"])
        flow_head.load_state_dict(ck0["flow"])
        m.to(device); fusion.to(device); flow_head.to(device)
        print(f"[init] warm-started from {init_ckpt}", flush=True)

    # EMA 影子模型（同样共享只读冻结 DINOv2 主干）
    m_ema = copy.deepcopy(m).eval()
    m_ema.enc.backbone = m.enc.backbone
    m_ema.enc_t.backbone = m.enc.backbone
    fusion_ema = copy.deepcopy(fusion).eval()
    flow_ema = copy.deepcopy(flow_head).eval()
    for mod in (m_ema, fusion_ema, flow_ema):
        for p in mod.parameters():
            p.requires_grad_(False)

    head_params = (
        list(m.enc.head_parameters())
        + list(fusion.parameters())
        + list(m.pred.parameters())
        + (list(m.pred_ens.parameters()) if m.pred_ens is not None else [])
        + list(m.act_idm.parameters())
        + list(m.meaning.parameters())
        + list(m.goal_proj.parameters())
        + list(m.quasimetric.parameters())
        + list(m.value_head.parameters())
        + list(m.proposal.parameters())
        + list(flow_head.parameters())
    )
    opt = torch.optim.AdamW(head_params, lr=lr, weight_decay=1e-4)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    cls_c, pat_c = cache["cls_clean"], cache["patch_clean"]
    cls_a, pat_a = cache["cls_aug"], cache["patch_aug"]
    has_noise = "cls_noise" in cache and "patch_noise" in cache
    cls_n = cache.get("cls_noise", cls_a)
    pat_n = cache.get("patch_noise", pat_a)
    n_valid = len(sampler.valid)

    trainable_m = sum(p.numel() for p in head_params) / 1e6
    frozen_m = sum(p.numel() for p in m.enc.backbone.parameters()) / 1e6
    print(
        f"[train:aloha-v9-dinov2] frozen_dino={frozen_m:.2f}M, trainable={trainable_m:.2f}M, "
        f"deploy_total={frozen_m+trainable_m:.2f}M, steps={steps}, bs={bs}, has_noise={has_noise}, "
        f"inv_w={inv_weight} on {device}...",
        flush=True,
    )
    t0 = time.perf_counter()

    for it in range(steps):
        t = sampler.valid[rng.integers(0, n_valid, bs)]
        ep_end = sampler.ep_end_idx[t]
        t_next = np.minimum(t + sampler.exec_steps, ep_end)

        t_idx = torch.from_numpy(t)
        tn_idx = torch.from_numpy(t_next)
        tg_idx = torch.from_numpy(ep_end)

        # 三视图采样（若开启 noise view：40% Clean / 30% 色相旋转 / 30% 传感器噪声+曝光）
        if has_noise:
            u = rng.random(bs)
            m_aug = torch.from_numpy((u >= 0.40) & (u < 0.70))
            m_noi = torch.from_numpy(u >= 0.70)

            def _pick(c0, c1, c2, idx):
                x0 = c0[idx]
                if x0.ndim == 2:
                    x1 = torch.where(m_aug[:, None], c1[idx], x0)
                    return torch.where(m_noi[:, None], c2[idx], x1).float().to(device)
                x1 = torch.where(m_aug[:, None, None, None], c1[idx], x0)
                return torch.where(m_noi[:, None, None, None], c2[idx], x1).float().to(device)

            c_t, p_t = _pick(cls_c, cls_a, cls_n, t_idx), _pick(pat_c, pat_a, pat_n, t_idx)
            c_n, p_n = _pick(cls_c, cls_a, cls_n, tn_idx), _pick(pat_c, pat_a, pat_n, tn_idx)
            c_g, p_g = _pick(cls_c, cls_a, cls_n, tg_idx), _pick(pat_c, pat_a, pat_n, tg_idx)
        else:
            aug_mask = torch.from_numpy(rng.random(bs) < aug_prob)
            c_t = torch.where(aug_mask[:, None], cls_a[t_idx], cls_c[t_idx]).float().to(device)
            p_t = torch.where(aug_mask[:, None, None, None], pat_a[t_idx], pat_c[t_idx]).float().to(device)
            c_n = torch.where(aug_mask[:, None], cls_a[tn_idx], cls_c[tn_idx]).float().to(device)
            p_n = torch.where(aug_mask[:, None, None, None], pat_a[tn_idx], pat_c[tn_idx]).float().to(device)
            c_g = torch.where(aug_mask[:, None], cls_a[tg_idx], cls_c[tg_idx]).float().to(device)
            p_g = torch.where(aug_mask[:, None, None, None], pat_a[tg_idx], pat_c[tg_idx]).float().to(device)

        # 轻微 DINOv2 特征正则抖动提升鲁棒性
        p_t = p_t + 0.02 * torch.randn_like(p_t)
        p_n = p_n + 0.02 * torch.randn_like(p_n)

        pos = torch.from_numpy(
            np.concatenate([sampler.states_norm[sampler.prev_idx[t]], sampler.states_norm[t]], axis=-1)
        ).to(device)
        pos2 = torch.from_numpy(
            np.concatenate([sampler.states_norm[sampler.prev_idx[t_next]], sampler.states_norm[t_next]], axis=-1)
        ).to(device)

        a_chunks = np.empty((bs, sampler.chunk, ACT_DIM), dtype=np.float32)
        for k in range(sampler.chunk):
            tk = np.minimum(t + k, ep_end)
            a_chunks[:, k] = sampler.actions_norm[tk]
        a_flat = torch.from_numpy(a_chunks.reshape(bs, sampler.chunk * ACT_DIM)).to(device)
        c1 = torch.from_numpy(sampler.rem_steps[t]).to(device)
        c2 = torch.from_numpy(sampler.rem_steps[t_next]).to(device)

        # 仅前向轻量空间关键点解码头（跳过已冻结的 DINOv2 主干！）
        s_img_all, _ = m.enc.forward_from_features(torch.cat([c_t, c_n], dim=0), torch.cat([p_t, p_n], dim=0))
        s_img, s2_img = s_img_all.chunk(2, dim=0)
        s = fusion(s_img, pos)
        s2_on = fusion(s2_img, pos2)
        with torch.no_grad():
            st_all, _ = m.enc_t.forward_from_features(torch.cat([c_n, c_g], dim=0), torch.cat([p_n, p_g], dim=0))
            s2_t_img, sg = st_all.chunk(2, dim=0)
            s2_t = fusion(s2_t_img, pos2)

        # 跨视图潜状态不变性对齐：同帧的噪声/色相视图必须对齐到 Clean 视图编码输出
        if inv_weight > 0.0:
            with torch.no_grad():
                s_clean_ref, _ = m.enc_t.forward_from_features(
                    cls_c[t_idx].float().to(device), pat_c[t_idx].float().to(device)
                )
            l_inv = F.mse_loss(s_img, s_clean_ref)
        else:
            l_inv = s.new_tensor(0.0)

        perm = torch.randperm(bs, device=device)
        half = bs // 2
        a_noisy = (a_flat + 0.30 * torch.randn_like(a_flat)).clamp(-1.0, 1.0)
        a_neg = torch.cat([a_flat[perm[:half]], a_noisy[half:]], dim=0)

        ens_preds = m.predict_ensemble(s, a_flat)
        p = ens_preds[0]
        ens_neg = m.predict_ensemble(s.detach(), a_neg)

        l_pred_terms, l_cf_terms = [], []
        for mi in range(ens_preds.shape[0]):
            w_mask = torch.ones(bs, device=device) if mi == 0 else (torch.rand(bs, device=device) < 0.8).float()
            if w_mask.sum() < 1.0:
                w_mask = torch.ones(bs, device=device)
            err_pos = (ens_preds[mi] - s2_t).pow(2).mean(dim=1)
            err_neg = (ens_neg[mi] - s2_t).pow(2).mean(dim=1)
            l_pred_terms.append((err_pos * w_mask).sum() / w_mask.sum())
            l_cf_terms.append((F.relu(err_pos - err_neg + 0.08) * w_mask).sum() / w_mask.sum())
        l_pred = torch.stack(l_pred_terms).mean()
        l_cf = torch.stack(l_cf_terms).mean()

        l_aidm = F.mse_loss(m.act_idm(torch.cat([s, s2_on], -1)), a_flat)
        l_sig = sigreg_isotropic_loss(s)[0]
        l_v = vicreg(s)
        d_adj = (s2_on - s).norm(dim=-1)
        d_far = (s[perm].detach() - s).norm(dim=-1)
        l_sf = 0.25 * d_adj.pow(2).mean() + F.relu(d_adj - d_far + 0.5).mean()
        l_world = l_pred + 0.25 * l_aidm + 0.30 * l_cf + 0.05 * l_v + 0.02 * l_sig + 0.03 * l_sf

        s_det, p_det, p_neg_det = s.detach(), p.detach(), ens_neg[0].detach()
        if it == 0 or (it + 1) % 8 == 0:
            m.meaning.update_stats(s_det, momentum=0.92)
        gf = m.goal_proj(sg - s_det)
        alpha = m.meaning.alpha(s_det, gf)
        d_g = m.meaning.dist(s_det, sg, alpha)
        d_g2 = m.meaning.dist(p_det, sg, alpha)
        l_metric = (d_g / (d_g.mean().detach() + 1e-6) - c1 / (c1.mean().detach() + 1e-6)).abs().mean()
        dg_step = (d_g2 - d_g) / (d_g.mean().detach() + 1e-6)
        dc_step = (c2 - c1) / (c1.mean().detach() + 1e-6)
        l_step = (dg_step - dc_step).abs().mean()
        h = m.meaning.spectrum_entropy(alpha).mean()
        l_meaning = l_metric + 1.5 * l_step + 2.0 * F.relu(0.60 - h) ** 2

        l_qm = m.quasimetric.contrastive_loss(s_det, s2_t, s_det[perm])
        l_val = F.smooth_l1_loss(m.value_head(s_det, sg), c1) + m.value_head.pessimistic_loss(
            p_det, p_neg_det, sg, c2, margin=0.20, neg_weight=0.5
        )
        l_gmm = m.proposal.loss(s, sg, a_flat)
        l_flow = flow_head.loss(s, sg, a_flat)

        loss = l_world + 0.4 * l_meaning + 0.2 * l_qm + 1.0 * l_val + 0.4 * l_gmm + 2.5 * l_flow + inv_weight * l_inv
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head_params, 1.0)
        opt.step()
        sched.step()
        _safe_ema_update(m.enc_t, m.enc, 0.995)

        ema_d = min(0.995, (1.0 + it) / (10.0 + it))
        _safe_ema_update(m_ema, m, ema_d)
        _safe_ema_update(fusion_ema, fusion, ema_d)
        _safe_ema_update(flow_ema, flow_head, ema_d)

        if (it + 1) % 3000 == 0 or (it + 1) == steps:
            print(
                f"  [{it+1}/{steps}] pred={l_pred.item():.4f} val={l_val.item():.4f} "
                f"gmm={l_gmm.item():.1f} flow={l_flow.item():.4f} ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )

    train_s = round(time.perf_counter() - t0, 1)
    return m_ema.eval(), fusion_ema.eval(), flow_ema.eval(), train_s


@torch.no_grad()
def eval_v9_domain(
    m,
    fusion,
    flow_head,
    sampler: AlohaPretrainedSampler,
    *,
    domain: str,
    n_episodes: int,
    seed_start: int,
    use_guard: bool,
    exec_steps: int = 24,
    chunk: int = 48,
    collect_adapter: Optional[OnlineWorldModelAdapter] = None,
    stat_aligner: Optional[OnlineInputStatAligner] = None,
    update_stat: bool = False,
    grip_mids: Tuple[float, float] = (0.0, 0.0),
) -> Dict[str, float]:
    m_cpu = m.to("cpu").eval()
    fu_cpu = fusion.to("cpu").eval()
    f_cpu = flow_head.to("cpu").eval()
    cy, cx = sampler.cy, sampler.cx
    s_g = m_cpu.enc_t(sampler.global_goal_obs_batch).mean(dim=0, keepdim=True)

    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos")
    succs, lifts, maxrs, pred_errs, latencies = [], [], [], [], []

    for ep in range(n_episodes):
        ep_rng = np.random.default_rng(seed_start + ep + 99991)
        obs, info = env.reset(seed=seed_start + ep)
        prev_pos = sampler.norm_state(obs["agent_pos"])
        prev_tail = None
        ep_max_r, ep_succ, step_i = 0.0, False, 0
        ep_transitions, ep_raw_pos = [], []

        while step_i < 400:
            raw_img = apply_v9_domain_shift(_preprocess_hi(obs["pixels"]["top"], cy, cx), domain, ep_rng)
            if stat_aligner is not None:
                if update_stat:
                    stat_aligner.observe(raw_img)
                cur_img = stat_aligner.transform(raw_img)
            else:
                cur_img = raw_img

            cur_raw_pos = np.asarray(obs["agent_pos"], dtype=np.float32).copy()
            cur_pos = sampler.norm_state(cur_raw_pos)
            pos_vec = np.concatenate([prev_pos, cur_pos], axis=-1).astype(np.float32)

            t_inf = time.perf_counter()
            o_t = torch.from_numpy(cur_img).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
            pos_t = torch.from_numpy(pos_vec).unsqueeze(0)
            s = fu_cpu(m_cpu.enc(o_t), pos_t)
            gf = m_cpu.goal_proj(s_g - s)
            alpha = m_cpu.meaning.alpha(s, gf)

            if use_guard:
                raw = f_cpu.sample(s, s_g, n_samples=16, n_steps=5, u_max=1.0, solver="heun", noise_scale=0.22)[0]
                cands = filter_in_manifold(raw, keep_k=8, knn=4)
                bi = _score_online_wxy(m_cpu, s, s_g, alpha, cands, prev_tail, exec_steps, chunk)
                chosen = cands[bi]
            else:
                chosen = f_cpu.sample(s, s_g, n_samples=1, n_steps=5, u_max=1.0, solver="heun", noise_scale=0.20)[0, 0]
            latencies.append((time.perf_counter() - t_inf) * 1000.0)

            s_pred = m_cpu.pred(s, chosen.unsqueeze(0))
            chosen_seq = chosen.view(chunk, ACT_DIM)
            prev_tail = chosen_seq[exec_steps:].clone() if exec_steps < chunk else None
            chunk_actions = sampler.unnorm_action(chosen_seq.numpy())

            done = False
            for k_step in range(exec_steps):
                if step_i >= 400:
                    break
                prev_pos = sampler.norm_state(obs["agent_pos"])
                obs, reward, terminated, truncated, info = env.step(chunk_actions[k_step])
                step_i += 1
                r_val = float(reward)
                if r_val > ep_max_r:
                    ep_max_r = r_val
                if bool(info.get("is_success", False)) or r_val >= 4.0:
                    ep_succ = True
                if terminated or truncated:
                    done = True
                    break

            nxt_raw = apply_v9_domain_shift(_preprocess_hi(obs["pixels"]["top"], cy, cx), domain, ep_rng)
            if stat_aligner is not None:
                if update_stat:
                    stat_aligner.observe(nxt_raw)
                nxt_img = stat_aligner.transform(nxt_raw)
            else:
                nxt_img = nxt_raw

            nxt_raw_pos = np.asarray(obs["agent_pos"], dtype=np.float32).copy()
            nxt_pos = sampler.norm_state(nxt_raw_pos)
            nxt_pos_vec = np.concatenate([prev_pos, nxt_pos], axis=-1).astype(np.float32)
            o_nxt = torch.from_numpy(nxt_img).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
            s_nxt_t = fu_cpu(m_cpu.enc_t(o_nxt), torch.from_numpy(nxt_pos_vec).unsqueeze(0))
            pred_errs.append(float((s_pred - s_nxt_t).pow(2).mean().item()))

            if collect_adapter is not None:
                ep_transitions.append((cur_img, pos_vec, chosen.numpy(), nxt_img, nxt_pos_vec))
                ep_raw_pos.append(nxt_raw_pos)
            if done:
                break

        if collect_adapter is not None and ep_transitions:
            progs = _compute_self_supervised_progress(ep_raw_pos, grip_mids[0], grip_mids[1])
            for (ci, pv, ch, ni, npv), pr in zip(ep_transitions, progs):
                collect_adapter.buffer.add(ci, pv, ch, ni, npv, prog=pr)

        succs.append(1.0 if ep_succ else 0.0)
        lifts.append(1.0 if ep_max_r >= 2.0 else 0.0)
        maxrs.append(ep_max_r)

    env.close()
    p50 = float(np.median(latencies)) if latencies else 0.0
    return {
        "success_rate": round(float(np.mean(succs)), 4),
        "lift_rate": round(float(np.mean(lifts)), 4),
        "mean_max_reward": round(float(np.mean(maxrs)), 4),
        "online_pred_mse": round(float(np.mean(pred_errs)), 5),
        "cpu_p50_ms": round(p50, 2),
        "cpu_hz": round(1000.0 / max(p50, 1e-3), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=18000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default="/tmp/wxy_aloha_data/aloha_v9_dinov2_s0.pt")
    ap.add_argument("--init_ckpt", default="")
    ap.add_argument("--cache", default="/tmp/wxy_aloha_data/dinov2_s_reg4_v9_cache.pt")
    ap.add_argument("--add_noise_view", action="store_true")
    ap.add_argument("--inv_weight", type=float, default=0.0)
    ap.add_argument("--skip_train", action="store_true")
    ap.add_argument("--out", default="results/bench_gym_aloha_v9_dinov2_s0.json")
    args = ap.parse_args()

    device = torch.device(args.device)
    data = load_lerobot_aloha_hi()
    sampler = AlohaPretrainedSampler(data, chunk=48, exec_steps=24, color_jitter=False)
    cy, cx = sampler.cy, sampler.cx
    ref_crops = data["frames"][:: max(1, len(data["frames"]) // 200), cy : cy + CROP_H, cx : cx + CROP_W]
    ref_aligner = OnlineInputStatAligner.from_images(ref_crops, momentum=0.02, strength=0.80, deadzone=0.02)
    r_mid = 0.5 * (float(data["states"][:, 6].min()) + float(data["states"][:, 6].max()))
    l_mid = 0.5 * (float(data["states"][:, 13].min()) + float(data["states"][:, 13].max()))
    grip_mids = (r_mid, l_mid)

    train_s = 0.0
    if args.skip_train and os.path.exists(args.ckpt):
        m, fusion, flow_head = _build_dino_models(48, 192, 3, torch.device("cpu"), pretrained=True)
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        m.load_state_dict(_strip_frozen_dino_keys(ck["m"]), strict=False)
        fusion.load_state_dict(ck["fusion"])
        flow_head.load_state_dict(ck["flow"])
        print(f"[load] loaded {args.ckpt}", flush=True)
    else:
        tmp_dino = FrozenDINOv2SpatialBackbone(cin=3, obs=CROP_H, out_dim=192, pretrained=True)
        cache = extract_or_load_dino_cache(
            tmp_dino, sampler, device, cache_path=args.cache, include_noise_view=args.add_noise_view
        )
        del tmp_dino
        m, fusion, flow_head, train_s = train_aloha_v9_dinov2(
            sampler,
            cache,
            device=device,
            steps=args.steps,
            bs=args.bs,
            lr=args.lr,
            inv_weight=args.inv_weight,
            init_ckpt=args.init_ckpt or None,
            seed=args.seed,
        )
        os.makedirs(os.path.dirname(args.ckpt) or ".", exist_ok=True)
        torch.save(
            {"m": _strip_frozen_dino_keys(m.state_dict()), "fusion": fusion.state_dict(), "flow": flow_head.state_dict()},
            args.ckpt,
        )
        print(f"[saved] ckpt -> {args.ckpt} (train {train_s}s)", flush=True)

    # 1) 全域 Zero-Shot 评测（Clean 50局标准集 + 30局未见过集 + 两种新物体颜色 + 新光照）
    eval_res: Dict[str, Dict] = {}
    eval_specs = [
        ("clean_std50", "clean", 50, 1000),
        ("clean_hold30", "clean", 30, 2000),
        ("new_object", "new_object", 30, 2000),
        ("new_object_green", "new_object_green", 30, 2000),
        ("new_lighting", "new_lighting", 30, 2000),
    ]
    for tag, dom, n_ep, s0 in eval_specs:
        r_flow = eval_v9_domain(m, fusion, flow_head, sampler, domain=dom, n_episodes=n_ep, seed_start=s0, use_guard=False)
        r_wxy = eval_v9_domain(m, fusion, flow_head, sampler, domain=dom, n_episodes=n_ep, seed_start=s0, use_guard=True)
        eval_res[tag] = {"flow_e24": r_flow, "wxy_flow_e24": r_wxy}
        print(
            f"[Zero-Shot|{tag:16s}] flow_e24: Succ={r_flow['success_rate']:.3f} Lift={r_flow['lift_rate']:.3f} "
            f"MaxR={r_flow['mean_max_reward']:.2f} ({r_flow['cpu_hz']:.0f}Hz) | "
            f"wxy_flow_e24: Succ={r_wxy['success_rate']:.3f} Lift={r_wxy['lift_rate']:.3f} "
            f"MaxR={r_wxy['mean_max_reward']:.2f} predMSE={r_wxy['online_pred_mse']:.4f} ({r_wxy['cpu_hz']:.0f}Hz)",
            flush=True,
        )

    # 2) 在 new_lighting 上叠加 1 轮无标注在线适应（OnlineWorldModelAdapter + OnlineInputStatAligner）
    m_ad = copy.deepcopy(m)
    m_ad.enc.backbone = m.enc.backbone
    m_ad.enc_t.backbone = m.enc.backbone
    fu_ad = copy.deepcopy(fusion)
    fl_ad = copy.deepcopy(flow_head)
    aligner = copy.deepcopy(ref_aligner)
    adapter = OnlineWorldModelAdapter(
        m_ad, fu_ad, lr_world=2.5e-4, anchor_weight=3e-3, adapt_visual_head=False, capacity=2000
    )
    s_goal = m_ad.enc_t(sampler.global_goal_obs_batch).mean(dim=0, keepdim=True)

    def _offline_sampler(bs_off: int, rng_off: np.random.Generator, dev: torch.device) -> Dict[str, torch.Tensor]:
        b = sampler.batch(bs_off, rng_off, dev)
        return dict(o=b["o"], pos=b["pos"], a=b["a"], o2=b["o2"], pos2=b["pos2"])

    eval_v9_domain(
        m_ad, fu_ad, fl_ad, sampler,
        domain="new_lighting", n_episodes=20, seed_start=3000, use_guard=True,
        collect_adapter=adapter, stat_aligner=aligner, update_stat=True, grip_mids=grip_mids,
    )
    t_ad = time.perf_counter()
    ad_stats = adapter.adapt(
        device=device, s_goal=s_goal, steps=80, bs=32,
        offline_sampler=_offline_sampler, offline_ratio=0.5, seed=args.seed + 17, safety_gate=True,
    )
    ad_stats["adapt_wall_s"] = round(time.perf_counter() - t_ad, 2)
    r_lit_flow_ad = eval_v9_domain(
        m_ad, fu_ad, fl_ad, sampler, domain="new_lighting", n_episodes=30, seed_start=2000,
        use_guard=False, stat_aligner=aligner, update_stat=False,
    )
    r_lit_wxy_ad = eval_v9_domain(
        m_ad, fu_ad, fl_ad, sampler, domain="new_lighting", n_episodes=30, seed_start=2000,
        use_guard=True, stat_aligner=aligner, update_stat=False,
    )
    r_clean_ret = eval_v9_domain(
        m_ad, fu_ad, fl_ad, sampler, domain="clean", n_episodes=20, seed_start=1000,
        use_guard=True, stat_aligner=None, update_stat=False,
    )
    eval_res["new_lighting_online_r1"] = {
        "adapt_stats": ad_stats,
        "flow_e24": r_lit_flow_ad,
        "wxy_flow_e24": r_lit_wxy_ad,
        "clean_retention": r_clean_ret,
    }
    print(
        f"[Online-R1|new_lighting    ] ({ad_stats['adapt_wall_s']}s) "
        f"flow_e24: Succ={r_lit_flow_ad['success_rate']:.3f} | "
        f"wxy_flow_e24: Succ={r_lit_wxy_ad['success_rate']:.3f} Lift={r_lit_wxy_ad['lift_rate']:.3f} "
        f"MaxR={r_lit_wxy_ad['mean_max_reward']:.2f} predMSE={r_lit_wxy_ad['online_pred_mse']:.4f} | "
        f"clean_ret: {r_clean_ret['success_rate']:.3f}",
        flush=True,
    )

    payload = {
        "benchmark": "gym_aloha/AlohaTransferCube-v0 [v9: Frozen DINOv2-Small-reg4 Spatial + Cross-Object/Lighting + Online Adapt]",
        "train_wall_s": train_s,
        "args": vars(args),
        "results": eval_res,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
