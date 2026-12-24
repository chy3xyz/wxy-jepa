"""官方 gym_aloha/AlohaTransferCube-v0 (3D MuJoCo 双臂 14-DoF) v6 预训练视觉骨干冲分脚本。

相对 v5 (160x216 从零训练) 的受控核心升级：
1. ImageNet-1K 预训练 ResNet-18 + FrozenBatchNorm2d（ACT 同款，彻底消除 BN 与 EMA/小 batch 漂移）
2. 双尺度 SpatialSoftmax：layer3 (stride-16, 48 kp) 精确定位 10px 红方块/夹爪指尖 + layer4 (stride-32, 32 kp + GAP) 语义表征
3. 单帧 RGB (cin=3, 对齐 ACT) + 28D 双帧关节本体 [q_{t-1}, q_t] + 轨迹一致的轻量亮度/对比度增强
4. 两阶段差异化学习率：前 500 步 linear-probe 冻结主干热身随机头，之后解冻并以 lr_backbone = 0.1 * lr 平滑余弦微调
"""

import argparse
import copy
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import cv2
import gymnasium as gym
import gym_aloha  # noqa: F401
from huggingface_hub import hf_hub_download
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

from wxyjepa import (
    PretrainedResNetSpatialBackbone,
    TemporalFlowActionHead,
    WXYJEPA,
    filter_in_manifold,
    sigreg_isotropic_loss,
)
from wxyjepa.model import vicreg

ACT_DIM = 14
IMG_H, IMG_W = 176, 232
CROP_H, CROP_W = 160, 216


def load_lerobot_aloha_hi(cache_dir: str = "/tmp/wxy_aloha_data") -> Dict[str, np.ndarray]:
    repo = "lerobot/aloha_sim_transfer_cube_human"
    pqs = [
        hf_hub_download(repo, f"data/chunk-000/file-00{i}.parquet", repo_type="dataset", local_dir=cache_dir)
        for i in range(3)
    ]
    mp4_path = hf_hub_download(
        repo, "videos/observation.images.top/chunk-000/file-000.mp4", repo_type="dataset", local_dir=cache_dir
    )

    acts, states, eps = [], [], []
    for p in pqs:
        tbl = pq.read_table(p)
        acts.append(np.asarray(tbl["action"].to_pylist(), dtype=np.float32))
        states.append(np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32))
        eps.append(np.asarray(tbl["episode_index"].to_pylist(), dtype=np.int64))
    actions = np.concatenate(acts, axis=0)
    states = np.concatenate(states, axis=0)
    ep_idx = np.concatenate(eps, axis=0)
    n = len(actions)

    npy_cache = os.path.join(cache_dir, f"frames_{IMG_H}x{IMG_W}.npy")
    if os.path.exists(npy_cache):
        frames = np.load(npy_cache, mmap_mode="r")
        assert frames.shape == (n, IMG_H, IMG_W, 3), f"缓存形状不匹配: {frames.shape}"
    else:
        cap = cv2.VideoCapture(mp4_path)
        frames = np.empty((n, IMG_H, IMG_W, 3), dtype=np.uint8)
        i = 0
        while i < n:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames[i] = cv2.resize(rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
            i += 1
        cap.release()
        assert i == n, f"帧数不匹配: video={i}, parquet={n}"
        np.save(npy_cache, frames)

    ep_end_idx = np.zeros(n, dtype=np.int64)
    rem_steps = np.zeros(n, dtype=np.float32)
    goal_indices: List[int] = []
    for e in np.unique(ep_idx):
        mask = np.where(ep_idx == e)[0]
        end_i = int(mask[-1])
        ep_end_idx[mask] = end_i
        ep_len = max(1, len(mask) - 1)
        rem_steps[mask] = np.maximum(0.0, (end_i - mask).astype(np.float32)) / float(ep_len)
        goal_indices.append(end_i)

    a_lo, a_hi = actions.min(axis=0), actions.max(axis=0)
    a_span = np.maximum(a_hi - a_lo, 1e-4)
    a_lo, a_hi = a_lo - 0.05 * a_span, a_hi + 0.05 * a_span

    s_lo, s_hi = states.min(axis=0), states.max(axis=0)
    s_span = np.maximum(s_hi - s_lo, 1e-4)
    s_lo, s_hi = s_lo - 0.05 * s_span, s_hi + 0.05 * s_span

    return dict(
        frames=frames,
        actions=actions,
        states=states,
        ep_idx=ep_idx,
        ep_end_idx=ep_end_idx,
        rem_steps=rem_steps,
        goal_indices=np.asarray(goal_indices[:16], dtype=np.int64),
        a_lo=a_lo.astype(np.float32),
        a_hi=a_hi.astype(np.float32),
        s_lo=s_lo.astype(np.float32),
        s_hi=s_hi.astype(np.float32),
    )


class AlohaPretrainedSampler:
    """采样单帧 160x216 RGB (cin=3)、28D 双帧本体状态 [q_{t-1}, q_t] 与 48 步 14-DoF 动作块。"""

    def __init__(self, data: Dict[str, np.ndarray], chunk: int = 48, exec_steps: int = 16, color_jitter: bool = True):
        self.frames = data["frames"]
        self.actions = data["actions"]
        self.states = data["states"]
        self.ep_idx = data["ep_idx"]
        self.ep_end_idx = data["ep_end_idx"]
        self.rem_steps = data["rem_steps"]
        self.a_lo, self.a_hi = data["a_lo"], data["a_hi"]
        self.s_lo, self.s_hi = data["s_lo"], data["s_hi"]
        self.chunk = int(chunk)
        self.exec_steps = int(exec_steps)
        self.color_jitter = bool(color_jitter)

        self.max_dy = IMG_H - CROP_H
        self.max_dx = IMG_W - CROP_W
        self.cy = self.max_dy // 2
        self.cx = self.max_dx // 2

        n = len(self.ep_idx)
        self.valid = np.arange(n, dtype=np.int64)
        prev = np.arange(n, dtype=np.int64) - 1
        prev[0] = 0
        ep_starts = np.where(np.diff(self.ep_idx, prepend=-1) != 0)[0]
        prev[ep_starts] = ep_starts
        self.prev_idx = prev

        self.states_norm = np.clip(
            2.0 * (self.states - self.s_lo) / (self.s_hi - self.s_lo) - 1.0, -1.0, 1.0
        ).astype(np.float32)
        self.actions_norm = np.clip(
            2.0 * (self.actions - self.a_lo) / (self.a_hi - self.a_lo) - 1.0, -1.0, 1.0
        ).astype(np.float32)

        g_list = []
        for g_idx in data["goal_indices"]:
            g_img = np.array(
                self.frames[int(g_idx), self.cy : self.cy + CROP_H, self.cx : self.cx + CROP_W], copy=True
            )
            g_list.append(torch.from_numpy(g_img).permute(2, 0, 1).float().div_(255.0))
        self.global_goal_obs_batch = torch.stack(g_list, dim=0)

    def norm_state(self, s_raw: np.ndarray) -> np.ndarray:
        return np.clip(2.0 * (s_raw.astype(np.float32) - self.s_lo) / (self.s_hi - self.s_lo) - 1.0, -1.0, 1.0)

    def unnorm_action(self, a_norm: np.ndarray) -> np.ndarray:
        return (0.5 * (a_norm + 1.0) * (self.a_hi - self.a_lo) + self.a_lo).astype(np.float32)

    def _crop_single(self, idx: np.ndarray, dy: np.ndarray, dx: np.ndarray) -> torch.Tensor:
        bs = len(idx)
        buf = np.empty((bs, CROP_H, CROP_W, 3), dtype=np.uint8)
        for i in range(bs):
            y0, x0 = int(dy[i]), int(dx[i])
            buf[i] = self.frames[idx[i], y0 : y0 + CROP_H, x0 : x0 + CROP_W]
        return torch.from_numpy(buf).permute(0, 3, 1, 2).float().div_(255.0)

    def batch(self, bs: int, rng: np.random.Generator, device: torch.device) -> Dict[str, torch.Tensor]:
        t = self.valid[rng.integers(0, len(self.valid), bs)]
        ep_end = self.ep_end_idx[t]
        t_next = np.minimum(t + self.exec_steps, ep_end)

        dy = rng.integers(0, self.max_dy + 1, bs)
        dx = rng.integers(0, self.max_dx + 1, bs)
        o = self._crop_single(t, dy, dx).to(device)
        o2 = self._crop_single(t_next, dy, dx).to(device)
        og = self._crop_single(ep_end, dy, dx).to(device)

        if self.color_jitter:
            # 轨迹一致的轻量亮度/对比度扰动（保留红方块色相）
            gain = torch.empty((bs, 1, 1, 1), device=device).uniform_(0.90, 1.10)
            bias = torch.empty((bs, 1, 1, 1), device=device).uniform_(-0.04, 0.04)
            o = (o * gain + bias).clamp_(0.0, 1.0)
            o2 = (o2 * gain + bias).clamp_(0.0, 1.0)
            og = (og * gain + bias).clamp_(0.0, 1.0)

        pos = torch.from_numpy(
            np.concatenate([self.states_norm[self.prev_idx[t]], self.states_norm[t]], axis=-1)
        ).to(device)
        pos2 = torch.from_numpy(
            np.concatenate([self.states_norm[self.prev_idx[t_next]], self.states_norm[t_next]], axis=-1)
        ).to(device)

        a_chunks = np.empty((bs, self.chunk, ACT_DIM), dtype=np.float32)
        for k in range(self.chunk):
            tk = np.minimum(t + k, ep_end)
            a_chunks[:, k] = self.actions_norm[tk]
        a_flat = torch.from_numpy(a_chunks.reshape(bs, self.chunk * ACT_DIM)).to(device)

        c1 = torch.from_numpy(self.rem_steps[t]).to(device)
        c2 = torch.from_numpy(self.rem_steps[t_next]).to(device)
        return dict(o=o, o2=o2, og=og, pos=pos, pos2=pos2, a=a_flat, cost=c1, cost2=c2)


class ProprioFusion(nn.Module):
    def __init__(self, in_dim: int = 28, d: int = 192):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, d))

    def forward(self, s_img: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return s_img + self.net(pos)


@torch.no_grad()
def _ema_update(ema_mod: nn.Module, cur_mod: nn.Module, decay: float = 0.995) -> None:
    for p_e, p_c in zip(ema_mod.parameters(), cur_mod.parameters()):
        p_e.mul_(decay).add_(p_c.detach(), alpha=1.0 - decay)
    for b_e, b_c in zip(ema_mod.buffers(), cur_mod.buffers()):
        b_e.copy_(b_c)


def _znorm_safe(x: torch.Tensor, min_std: float = 0.05) -> torch.Tensor:
    std = x.std(unbiased=False).clamp_min(min_std)
    return (x - x.mean()) / std


def _build_models(
    chunk: int,
    latent_d: int,
    n_ens: int,
    device: torch.device,
    *,
    arch: str = "resnet18",
    pretrained: bool = True,
    freeze_stages: int = 0,
):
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
    m.enc = PretrainedResNetSpatialBackbone(
        cin=3,
        obs=CROP_H,
        out_dim=latent_d,
        arch=arch,
        pretrained=pretrained,
        freeze_bn=True,
        freeze_stages=freeze_stages,
        num_kp_l3=48,
        num_kp_l4=32,
    )
    m.enc_t = copy.deepcopy(m.enc)
    for p in m.enc_t.parameters():
        p.requires_grad_(False)
    m.backbone_name = f"{arch}_spatial"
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


def train_aloha_v6(
    sampler: AlohaPretrainedSampler,
    *,
    device: torch.device,
    steps: int = 24000,
    bs: int = 48,
    lr: float = 4e-4,
    lr_backbone: float = 4e-5,
    warmup_steps: int = 1000,
    freeze_trunk_steps: int = 500,
    freeze_stages: int = 0,
    latent_d: int = 192,
    n_ens: int = 3,
    arch: str = "resnet18",
    pretrained: bool = True,
    seed: int = 0,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m, fusion, flow_head = _build_models(
        sampler.chunk,
        latent_d,
        n_ens,
        device,
        arch=arch,
        pretrained=pretrained,
        freeze_stages=freeze_stages,
    )

    m_ema = copy.deepcopy(m).eval()
    fusion_ema = copy.deepcopy(fusion).eval()
    flow_ema = copy.deepcopy(flow_head).eval()
    for mod in (m_ema, fusion_ema, flow_ema):
        for p in mod.parameters():
            p.requires_grad_(False)

    trunk_params = list(m.enc.trunk_parameters())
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
    all_params = trunk_params + head_params

    opt = torch.optim.AdamW(
        [
            {"params": trunk_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr},
        ],
        weight_decay=1e-4,
    )

    def trunk_lr_lambda(step: int) -> float:
        if step < freeze_trunk_steps:
            return 0.0
        eff = step - freeze_trunk_steps
        trunk_warm = min(500, max(1, (steps - freeze_trunk_steps) // 10))
        if eff < trunk_warm:
            return float(eff + 1) / float(trunk_warm)
        prog = float(eff - trunk_warm) / float(max(1, steps - freeze_trunk_steps - trunk_warm))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    def head_lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, [trunk_lr_lambda, head_lr_lambda])

    if freeze_trunk_steps > 0:
        m.enc.set_trunk_trainable(False)

    print(
        f"[train:aloha-v6-{arch}] pretrained={pretrained}, {CROP_H}x{CROP_W} (cin=3), "
        f"d={latent_d}, n_ens={n_ens}, chunk={sampler.chunk}, bs={bs}, "
        f"lr={lr:.1e}/bb={lr_backbone:.1e}, freeze_trunk={freeze_trunk_steps} "
        f"on {device} ({steps} steps, ~{steps*bs/len(sampler.valid):.1f} epochs)...",
        flush=True,
    )
    t0 = time.perf_counter()

    for it in range(steps):
        if freeze_trunk_steps > 0 and it == freeze_trunk_steps:
            m.enc.set_trunk_trainable(True)
            print(f"  [unfreeze] step {it}: ResNet trunk unfrozen (lr_backbone={lr_backbone:.1e})", flush=True)

        b = sampler.batch(bs, rng, device)
        # FrozenBN 下合并 o/o2 与 o2/og 批量前向完全等价，显著提升 MPS 利用率
        s_img_all = m.enc(torch.cat([b["o"], b["o2"]], dim=0))
        s_img, s2_img = s_img_all.chunk(2, dim=0)
        s = fusion(s_img, b["pos"])
        s2_on = fusion(s2_img, b["pos2"])
        with torch.no_grad():
            st_all = m.enc_t(torch.cat([b["o2"], b["og"]], dim=0))
            s2_t_img, sg = st_all.chunk(2, dim=0)
            s2_t = fusion(s2_t_img, b["pos2"])

        perm = torch.randperm(bs, device=device)
        half = bs // 2
        a_noisy = (b["a"] + 0.30 * torch.randn_like(b["a"])).clamp(-1.0, 1.0)
        a_neg = torch.cat([b["a"][perm[:half]], a_noisy[half:]], dim=0)

        ens_preds = m.predict_ensemble(s, b["a"])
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

        l_aidm = F.mse_loss(m.act_idm(torch.cat([s, s2_on], -1)), b["a"])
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
        c1, c2 = b["cost"], b["cost2"]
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

        l_gmm = m.proposal.loss(s, sg, b["a"])
        l_flow = flow_head.loss(s, sg, b["a"])

        loss = l_world + 0.4 * l_meaning + 0.2 * l_qm + 1.0 * l_val + 0.4 * l_gmm + 2.5 * l_flow
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()
        m.ema_update(0.995)

        ema_d = min(0.995, (1.0 + it) / (10.0 + it))
        _ema_update(m_ema, m, ema_d)
        _ema_update(fusion_ema, fusion, ema_d)
        _ema_update(flow_ema, flow_head, ema_d)

        if (it + 1) % 4000 == 0 or (steps <= 500 and (it + 1) == steps):
            print(
                f"  [{it+1}/{steps}] pred={l_pred.item():.4f} val={l_val.item():.4f} "
                f"gmm={l_gmm.item():.1f} flow={l_flow.item():.4f} ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )

    train_s = time.perf_counter() - t0
    return m_ema.eval(), fusion_ema.eval(), flow_ema.eval(), {"train_s": round(train_s, 1)}


@torch.no_grad()
def _score_with_wxy_ensemble(
    m_cpu: WXYJEPA,
    s: torch.Tensor,
    s_g: torch.Tensor,
    alpha: torch.Tensor,
    cands: torch.Tensor,
    prev_tail: Optional[torch.Tensor],
    exec_steps: int,
    chunk: int,
) -> int:
    k = cands.shape[0]
    s_exp, sg_exp, al_exp = s.expand(k, -1), s_g.expand(k, -1), alpha.expand(k, -1)
    ens_p = m_cpu.predict_ensemble(s_exp, cands)
    m_cnt = ens_p.shape[0]
    v_all = torch.stack([m_cpu.value_head(ens_p[i], sg_exp) for i in range(m_cnt)], dim=0)
    d_all = torch.stack([m_cpu.meaning.dist(ens_p[i], sg_exp, al_exp) for i in range(m_cnt)], dim=0)
    c_q = m_cpu.quasimetric.dist(ens_p[0], sg_exp)

    v_mean, d_mean = v_all.mean(dim=0), d_all.mean(dim=0)
    u_pen = (
        _znorm_safe(v_all.std(dim=0, unbiased=False), 0.02)
        + 0.5 * _znorm_safe(ens_p.std(dim=0, unbiased=False).norm(dim=-1), 0.02)
        if m_cnt > 1
        else torch.zeros_like(v_mean)
    )
    score = (
        0.65 * _znorm_safe(v_mean, 0.05)
        + 0.25 * _znorm_safe(d_mean, 0.05)
        + 0.10 * _znorm_safe(c_q, 0.05)
        + 0.30 * u_pen
    )
    if prev_tail is not None and exec_steps < chunk:
        overlap = chunk - exec_steps
        cur_head = cands.view(k, chunk, ACT_DIM)[:, :overlap]
        cont_dist = (cur_head - prev_tail.unsqueeze(0)).pow(2).mean(dim=(1, 2)).sqrt()
        score = score + 0.08 * _znorm_safe(cont_dist, 0.05)
    return int(score.argmin())


def _preprocess_hi(raw_rgb: np.ndarray, cy: int, cx: int) -> np.ndarray:
    small = cv2.resize(raw_rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    return small[cy : cy + CROP_H, cx : cx + CROP_W]


@torch.no_grad()
def eval_aloha_v6(
    m: WXYJEPA,
    fusion: ProprioFusion,
    flow_head: TemporalFlowActionHead,
    sampler: AlohaPretrainedSampler,
    *,
    chunk: int = 48,
    n_episodes: int = 50,
    max_steps: int = 400,
    seed_start: int = 1000,
    gmm_prob_thr: float = 0.25,
) -> Dict[str, Dict[str, float]]:
    m_cpu = m.to("cpu").eval()
    fu_cpu = fusion.to("cpu").eval()
    f_cpu = flow_head.to("cpu").eval()
    cy, cx = sampler.cy, sampler.cx
    s_g = m_cpu.enc_t(sampler.global_goal_obs_batch).mean(dim=0, keepdim=True)

    mode_specs = [
        ("gmm_te",       dict(kind="gmm",      te=True,  exec_steps=2,  noise=0.0)),
        ("wxy_gmm_te",   dict(kind="wxy_gmm",  te=True,  exec_steps=2,  noise=0.0)),
        ("flow_e16",     dict(kind="flow",     te=False, exec_steps=16, noise=0.20)),
        ("flow_e24",     dict(kind="flow",     te=False, exec_steps=24, noise=0.20)),
        ("wxy_flow_e16", dict(kind="wxy_flow", te=False, exec_steps=16, noise=0.25)),
        ("wxy_flow_e24", dict(kind="wxy_flow", te=False, exec_steps=24, noise=0.25)),
    ]

    out: Dict[str, Dict[str, float]] = {}
    for mode, spec in mode_specs:
        env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos")
        max_rewards, successes, lifts, latencies_ms = [], [], [], []
        use_te = spec["te"]
        ex = spec["exec_steps"]

        for ep in range(n_episodes):
            obs, info = env.reset(seed=seed_start + ep)
            prev_pos = sampler.norm_state(obs["agent_pos"])
            prev_tail: Optional[torch.Tensor] = None
            te_buf: List[Tuple[int, np.ndarray]] = []
            ep_max_r, ep_succ, step_i = 0.0, False, 0

            while step_i < max_steps:
                cur_img = _preprocess_hi(obs["pixels"]["top"], cy, cx)
                cur_pos = sampler.norm_state(obs["agent_pos"])
                o_t = torch.from_numpy(cur_img).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
                pos_t = torch.from_numpy(np.concatenate([prev_pos, cur_pos], -1)).unsqueeze(0)

                t0 = time.perf_counter()
                s = fu_cpu(m_cpu.enc(o_t), pos_t)
                gf = m_cpu.goal_proj(s_g - s)
                alpha = m_cpu.meaning.alpha(s, gf)

                kind = spec["kind"]
                if kind == "gmm":
                    logits, means, _ = m_cpu.proposal(s, s_g)
                    chosen = means[0, int(logits[0].argmax())].clamp(-1.0, 1.0)
                elif kind == "wxy_gmm":
                    logits, means, _ = m_cpu.proposal(s, s_g)
                    probs = torch.softmax(logits[0], dim=-1)
                    valid_idx = torch.where(probs >= gmm_prob_thr)[0]
                    if len(valid_idx) == 0:
                        valid_idx = torch.tensor([int(probs.argmax())])
                    cands = means[0, valid_idx].clamp(-1.0, 1.0)
                    chosen = (
                        cands[0]
                        if cands.shape[0] == 1
                        else cands[_score_with_wxy_ensemble(m_cpu, s, s_g, alpha, cands, prev_tail, ex, chunk)]
                    )
                elif kind == "flow":
                    chosen = f_cpu.sample(
                        s, s_g, n_samples=1, n_steps=5, u_max=1.0, solver="heun", noise_scale=spec["noise"]
                    )[0, 0]
                elif kind == "wxy_flow":
                    raw = f_cpu.sample(
                        s, s_g, n_samples=16, n_steps=5, u_max=1.0, solver="heun", noise_scale=spec["noise"]
                    )[0]
                    cands = filter_in_manifold(raw, keep_k=8, knn=4)
                    bi = _score_with_wxy_ensemble(m_cpu, s, s_g, alpha, cands, prev_tail, ex, chunk)
                    chosen = cands[bi]
                else:
                    raise ValueError(kind)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                chosen_seq = chosen.view(chunk, ACT_DIM)
                prev_tail = chosen_seq[ex:].clone() if ex < chunk else None
                chunk_actions = sampler.unnorm_action(chosen_seq.numpy())
                if use_te:
                    te_buf.append((step_i, chunk_actions))
                    te_buf = [(t_p, arr) for (t_p, arr) in te_buf if t_p + chunk > step_i]

                done = False
                for k_step in range(ex):
                    if step_i >= max_steps:
                        break
                    if use_te:
                        ws, acts_t = [], []
                        for t_p, arr in te_buf:
                            off = step_i - t_p
                            if 0 <= off < chunk:
                                ws.append(math.exp(-0.01 * off))
                                acts_t.append(arr[off])
                        w_arr = np.asarray(ws, dtype=np.float32)
                        w_arr /= w_arr.sum()
                        act_exec = np.tensordot(w_arr, np.stack(acts_t, axis=0), axes=(0, 0)).astype(np.float32)
                    else:
                        act_exec = chunk_actions[k_step]
                    prev_pos = sampler.norm_state(obs["agent_pos"])
                    obs, reward, terminated, truncated, info = env.step(act_exec)
                    step_i += 1
                    r_val = float(reward)
                    if r_val > ep_max_r:
                        ep_max_r = r_val
                    if bool(info.get("is_success", False)) or r_val >= 4.0:
                        ep_succ = True
                    if terminated or truncated:
                        done = True
                        break
                if done:
                    break

            max_rewards.append(ep_max_r)
            successes.append(1.0 if ep_succ else 0.0)
            lifts.append(1.0 if ep_max_r >= 2.0 else 0.0)

        env.close()
        p50 = float(np.percentile(latencies_ms, 50))
        p99 = float(np.percentile(latencies_ms, 99))
        out[mode] = {
            "success_rate": round(float(np.mean(successes)), 4),
            "lift_rate": round(float(np.mean(lifts)), 4),
            "mean_max_reward": round(float(np.mean(max_rewards)), 4),
            "std_max_reward": round(float(np.std(max_rewards)), 4),
            "p50_ms": round(p50, 2),
            "p99_ms": round(p99, 2),
            "hz": round(1000.0 / max(p50, 1e-6), 1),
        }
        print(
            f"[eval:{mode:<14}] Succ(r>=4)={out[mode]['success_rate']:.3f} | "
            f"Lift(r>=2)={out[mode]['lift_rate']:.3f} | "
            f"MaxR={out[mode]['mean_max_reward']:.2f}±{out[mode]['std_max_reward']:.2f} | "
            f"CPU P50={p50:.2f}ms ({out[mode]['hz']:.0f}Hz)",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet34"])
    ap.add_argument("--no_pretrained", action="store_true", help="关闭 ImageNet 预训练（消融用）")
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--lr_backbone", type=float, default=4e-5)
    ap.add_argument("--freeze_trunk_steps", type=int, default=500)
    ap.add_argument("--freeze_stages", type=int, default=0)
    ap.add_argument("--no_color_jitter", action="store_true")
    ap.add_argument("--chunk", type=int, default=48)
    ap.add_argument("--exec_steps", type=int, default=16)
    ap.add_argument("--latent_d", type=int, default=192)
    ap.add_argument("--n_ens", type=int, default=3)
    ap.add_argument("--eval_eps", type=int, default=50)
    ap.add_argument("--gmm_prob_thr", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_ckpt", default="")
    ap.add_argument("--load_ckpt", default="")
    ap.add_argument("--out", default="results/bench_gym_aloha_v6_pretrained_s0.json")
    args = ap.parse_args()

    t_load = time.perf_counter()
    data = load_lerobot_aloha_hi()
    sampler = AlohaPretrainedSampler(
        data, chunk=args.chunk, exec_steps=args.exec_steps, color_jitter=not args.no_color_jitter
    )
    print(f"[data] ALOHA hi-res {IMG_H}x{IMG_W} loaded in {time.perf_counter()-t_load:.1f}s", flush=True)

    pretrained = not args.no_pretrained
    if args.load_ckpt:
        ckpt = torch.load(args.load_ckpt, map_location="cpu", weights_only=False)
        m, fusion, flow_head = _build_models(
            args.chunk,
            args.latent_d,
            args.n_ens,
            torch.device("cpu"),
            arch=args.arch,
            pretrained=False,
            freeze_stages=args.freeze_stages,
        )
        m.load_state_dict(ckpt["m"], strict=False)
        fusion.load_state_dict(ckpt["fusion"])
        flow_head.load_state_dict(ckpt["flow"])
        t_info = ckpt.get("train_time", {"train_s": 0.0})
        print(f"[load_ckpt] {args.load_ckpt}", flush=True)
    else:
        m, fusion, flow_head, t_info = train_aloha_v6(
            sampler,
            device=torch.device(args.device),
            steps=args.steps,
            bs=args.bs,
            lr=args.lr,
            lr_backbone=args.lr_backbone,
            freeze_trunk_steps=args.freeze_trunk_steps,
            freeze_stages=args.freeze_stages,
            latent_d=args.latent_d,
            n_ens=args.n_ens,
            arch=args.arch,
            pretrained=pretrained,
            seed=args.seed,
        )
        if args.save_ckpt:
            os.makedirs(os.path.dirname(args.save_ckpt) or ".", exist_ok=True)
            torch.save(
                {"m": m.state_dict(), "fusion": fusion.state_dict(), "flow": flow_head.state_dict(), "train_time": t_info},
                args.save_ckpt,
            )
            print(f"[save_ckpt] {args.save_ckpt}", flush=True)

    n_params = (
        sum(p.numel() for p in m.parameters())
        + sum(p.numel() for p in fusion.parameters())
        + sum(p.numel() for p in flow_head.parameters())
    )
    deploy_params = n_params - sum(p.numel() for p in m.enc_t.parameters())
    eval_res = eval_aloha_v6(
        m, fusion, flow_head, sampler, chunk=args.chunk, n_episodes=args.eval_eps, gmm_prob_thr=args.gmm_prob_thr
    )

    payload = {
        "benchmark": (
            f"gym_aloha/AlohaTransferCube-v0 (3D MuJoCo 14-DoF) + lerobot 50 demos "
            f"[v6 pretrained={pretrained} {args.arch}_spatial {CROP_H}x{CROP_W}, d={args.latent_d}]"
        ),
        "args": vars(args),
        "params_m": round(n_params / 1e6, 3),
        "deploy_params_m": round(deploy_params / 1e6, 3),
        "train_time": t_info,
        "results": eval_res,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
