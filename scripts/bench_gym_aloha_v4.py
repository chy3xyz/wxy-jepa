"""官方标准 gym-aloha (3D MuJoCo 双臂 14-DoF) + lerobot/aloha_sim_transfer_cube_human (50 条人类示教) 基准脚本。

完全对齐 ACT / Diffusion Policy / LeRobot 官方 ALOHA TransferCube 评测协议：
- 环境：`gym_aloha/AlohaTransferCube-v0`（3D MuJoCo 双臂 14-DoF 抓取并传递红方块，50 Hz，每局 400 步）
- 数据：`lerobot/aloha_sim_transfer_cube_human`（50 条人类示教，20,000 帧 480x640 RGB + 14D 关节状态/动作）
- 视觉：`96x128`（保持 3:4 原比例，本地缓存 `.npy` 秒级重载）-> `RandomCrop(88x120)` / `CenterCrop(88x120)`
- 架构：复用 WXY-JEPA v4 全套核心改良（`d=128`, `ResNetSpatialBackbone`, `action_scale=1.0`, `n_ens=3` 悲观护栏,
  `GoalValueHead.pessimistic_loss`, `TemporalFlowActionHead` 1D 时序 U-Net + Heun-5 + k-NN 流形过滤）
- 动作块：`chunk=32` (0.64s @ 50Hz), `exec_steps=16` (0.32s), `a_dim=448`（14-DoF × 32 步），按关节 min/max 归一化
- 指标：官方 `Success (r>=4)`、`Lift (r>=2)`、`MeanMaxReward (0..4)` 与纯 CPU 推理延迟（50 局种子 1000..1049）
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
    TemporalFlowActionHead,
    WXYJEPA,
    filter_in_manifold,
    sigreg_isotropic_loss,
)
from wxyjepa.model import vicreg

ACT_DIM = 14
IMG_H, IMG_W = 96, 128
CROP_H, CROP_W = 88, 120


def load_lerobot_aloha(cache_dir: str = "/tmp/wxy_aloha_data") -> Dict[str, np.ndarray]:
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

    # 缓存缩放后的 96x128 RGB 帧，避免跨 seed 重复解码 AV1 视频
    npy_cache = os.path.join(cache_dir, f"frames_{IMG_H}x{IMG_W}.npy")
    if os.path.exists(npy_cache):
        frames = np.load(npy_cache)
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

    # 按关节统计范围（留 5% 裕度）做 [-1, 1] 归一化
    a_lo = actions.min(axis=0)
    a_hi = actions.max(axis=0)
    a_span = np.maximum(a_hi - a_lo, 1e-4)
    a_lo = a_lo - 0.05 * a_span
    a_hi = a_hi + 0.05 * a_span

    s_lo = states.min(axis=0)
    s_hi = states.max(axis=0)
    s_span = np.maximum(s_hi - s_lo, 1e-4)
    s_lo = s_lo - 0.05 * s_span
    s_hi = s_hi + 0.05 * s_span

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


class AlohaChunkSampler:
    """采样 2 帧 88x120 RGB (cin=6)、28D 双帧关节状态与 chunk 步 14-DoF 动作块。"""

    def __init__(self, data: Dict[str, np.ndarray], chunk: int = 32, exec_steps: int = 16):
        self.frames = data["frames"]
        self.actions = data["actions"]
        self.states = data["states"]
        self.ep_idx = data["ep_idx"]
        self.ep_end_idx = data["ep_end_idx"]
        self.rem_steps = data["rem_steps"]
        self.a_lo = data["a_lo"]
        self.a_hi = data["a_hi"]
        self.s_lo = data["s_lo"]
        self.s_hi = data["s_hi"]
        self.chunk = int(chunk)
        self.exec_steps = int(exec_steps)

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

        # 预归一化状态与动作到 [-1, 1]
        self.states_norm = np.clip(2.0 * (self.states - self.s_lo) / (self.s_hi - self.s_lo) - 1.0, -1.0, 1.0).astype(np.float32)
        self.actions_norm = np.clip(2.0 * (self.actions - self.a_lo) / (self.a_hi - self.a_lo) - 1.0, -1.0, 1.0).astype(np.float32)

        # 16 条示教的终点帧用于推理期视觉目标均值
        g_list = []
        for g_idx in data["goal_indices"]:
            g_img = self.frames[int(g_idx), self.cy : self.cy + CROP_H, self.cx : self.cx + CROP_W]
            g_cat = np.concatenate([g_img, g_img], axis=-1)
            g_list.append(torch.from_numpy(g_cat).permute(2, 0, 1).float().div_(255.0))
        self.global_goal_obs_batch = torch.stack(g_list, dim=0)

    def norm_state(self, s_raw: np.ndarray) -> np.ndarray:
        return np.clip(2.0 * (s_raw.astype(np.float32) - self.s_lo) / (self.s_hi - self.s_lo) - 1.0, -1.0, 1.0)

    def unnorm_action(self, a_norm: np.ndarray) -> np.ndarray:
        return (0.5 * (a_norm + 1.0) * (self.a_hi - self.a_lo) + self.a_lo).astype(np.float32)

    def _crop_stack(self, idx: np.ndarray, dy: np.ndarray, dx: np.ndarray) -> torch.Tensor:
        bs = len(idx)
        buf = np.empty((bs, CROP_H, CROP_W, 6), dtype=np.uint8)
        p_idx = self.prev_idx[idx]
        for i in range(bs):
            y0, x0 = int(dy[i]), int(dx[i])
            buf[i, :, :, :3] = self.frames[p_idx[i], y0 : y0 + CROP_H, x0 : x0 + CROP_W]
            buf[i, :, :, 3:] = self.frames[idx[i], y0 : y0 + CROP_H, x0 : x0 + CROP_W]
        return torch.from_numpy(buf).permute(0, 3, 1, 2).float().div_(255.0)

    def batch(self, bs: int, rng: np.random.Generator, device: torch.device) -> Dict[str, torch.Tensor]:
        t = self.valid[rng.integers(0, len(self.valid), bs)]
        ep_end = self.ep_end_idx[t]
        t_next = np.minimum(t + self.exec_steps, ep_end)

        dy = rng.integers(0, self.max_dy + 1, bs)
        dx = rng.integers(0, self.max_dx + 1, bs)
        o = self._crop_stack(t, dy, dx).to(device)
        o2 = self._crop_stack(t_next, dy, dx).to(device)
        og = self._crop_stack(ep_end, dy, dx).to(device)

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

        tp = self.prev_idx[t]
        prev_chunks = np.empty((bs, self.chunk, ACT_DIM), dtype=np.float32)
        for k in range(self.chunk):
            tk = np.minimum(tp + k, ep_end)
            prev_chunks[:, k] = self.actions_norm[tk]
        prev_flat = torch.from_numpy(prev_chunks.reshape(bs, self.chunk * ACT_DIM)).to(device)

        c1 = torch.from_numpy(self.rem_steps[t]).to(device)
        c2 = torch.from_numpy(self.rem_steps[t_next]).to(device)

        return dict(o=o, o2=o2, og=og, pos=pos, pos2=pos2, a=a_flat, prev_a=prev_flat, cost=c1, cost2=c2)


class ProprioFusion(nn.Module):
    """将 28D 双帧关节状态 [q_{t-1}, q_t] 残差融合进潜状态。"""

    def __init__(self, in_dim: int = 28, d: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, d))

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


def train_aloha_v4(
    sampler: AlohaChunkSampler,
    *,
    device: torch.device,
    steps: int = 24000,
    bs: int = 64,
    lr: float = 5e-4,
    warmup_steps: int = 1000,
    latent_d: int = 128,
    n_ens: int = 3,
    seed: int = 0,
) -> Tuple[WXYJEPA, ProprioFusion, TemporalFlowActionHead, Dict[str, float]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    a_dim = sampler.chunk * ACT_DIM

    m = WXYJEPA(
        cin=6,
        obs=CROP_H,
        a_dim=a_dim,
        d=latent_d,
        metric="gauge",
        backbone="resnet_spatial",
        n_ens=n_ens,
        action_scale=1.0,
        pred_hidden=256,
        pred_norm=True,
        with_causal_self=True,
        with_cont_act=True,
        with_quasimetric=True,
        with_value_head=True,
        proposal_head="gmm",
        gmm_modes=4,
        gmm_hidden=512,
    ).to(device)
    m.no_priv_state = True
    fusion = ProprioFusion(in_dim=ACT_DIM * 2, d=latent_d).to(device)
    flow_head = TemporalFlowActionHead(
        z_dim=latent_d,
        chunk=sampler.chunk,
        act_dim=ACT_DIM,
        channels=128,
        cond_dim=256,
        time_dim=64,
        use_goal=False,
    ).to(device)

    m_ema = copy.deepcopy(m).eval()
    fusion_ema = copy.deepcopy(fusion).eval()
    flow_ema = copy.deepcopy(flow_head).eval()
    for mod in (m_ema, fusion_ema, flow_ema):
        for p in mod.parameters():
            p.requires_grad_(False)

    all_params = (
        list(m.enc.parameters())
        + list(fusion.parameters())
        + list(m.pred.parameters())
        + (list(m.pred_ens.parameters()) if m.pred_ens is not None else [])
        + list(m.act_idm.parameters())
        + list(m.meaning.parameters())
        + list(m.goal_proj.parameters())
        + list(m.quasimetric.parameters())
        + list(m.value_head.parameters())
        + list(m.cont_act.parameters())
        + list(m.proposal.parameters())
        + list(flow_head.parameters())
    )
    opt = torch.optim.AdamW(all_params, lr=lr, weight_decay=1e-4)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    print(
        f"[train:aloha-v4] d={latent_d}, n_ens={n_ens}, chunk={sampler.chunk}, exec={sampler.exec_steps}, "
        f"a_dim={a_dim} on {device} ({steps} steps, ~{steps*bs/len(sampler.valid):.1f} epochs)...",
        flush=True,
    )
    t0 = time.perf_counter()

    for it in range(steps):
        b = sampler.batch(bs, rng, device)
        s = fusion(m.enc(b["o"]), b["pos"])
        with torch.no_grad():
            s2_t = fusion(m.enc_t(b["o2"]), b["pos2"])
            sg = m.enc_t(b["og"])
        s2_on = fusion(m.enc(b["o2"]), b["pos2"])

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
        if it == 0 or (it + 1) % 4 == 0:
            m.meaning.update_stats(s_det, momentum=0.96)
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

        l_cont = m.cont_act.nll(s_det, sg - s_det, b["prev_a"], b["a"])
        l_gmm = m.proposal.loss(s, sg, b["a"])
        l_flow = flow_head.loss(s, sg, b["a"])

        loss = (
            l_world
            + 0.4 * l_meaning
            + 0.2 * l_qm
            + 1.0 * l_val
            + 0.5 * l_cont
            + 0.5 * l_gmm
            + 2.0 * l_flow
        )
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

        if (it + 1) % 4000 == 0:
            print(
                f"  [{it+1}/{steps}] pred={l_pred.item():.4f} val={l_val.item():.4f} "
                f"gmm={l_gmm.item():.1f} flow={l_flow.item():.4f}",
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
    prev_tail: Optional[torch.Tensor] = None,
    exec_steps: int = 16,
    chunk: int = 32,
) -> int:
    k = cands.shape[0]
    s_exp = s.expand(k, -1)
    sg_exp = s_g.expand(k, -1)
    al_exp = alpha.expand(k, -1)

    ens_p = m_cpu.predict_ensemble(s_exp, cands)
    m_cnt = ens_p.shape[0]
    v_all = torch.stack([m_cpu.value_head(ens_p[i], sg_exp) for i in range(m_cnt)], dim=0)
    d_all = torch.stack([m_cpu.meaning.dist(ens_p[i], sg_exp, al_exp) for i in range(m_cnt)], dim=0)
    c_q = m_cpu.quasimetric.dist(ens_p[0], sg_exp)

    v_mean = v_all.mean(dim=0)
    d_mean = d_all.mean(dim=0)
    if m_cnt > 1:
        u_val = v_all.std(dim=0, unbiased=False)
        u_lat = ens_p.std(dim=0, unbiased=False).norm(dim=-1)
        u_pen = _znorm_safe(u_val, 0.02) + 0.5 * _znorm_safe(u_lat, 0.02)
    else:
        u_pen = torch.zeros_like(v_mean)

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


def _preprocess_frame(raw_rgb: np.ndarray, cy: int, cx: int) -> np.ndarray:
    small = cv2.resize(raw_rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    return small[cy : cy + CROP_H, cx : cx + CROP_W]


@torch.no_grad()
def _select_action_chunk(
    mode: str,
    m_cpu: WXYJEPA,
    f_cpu: TemporalFlowActionHead,
    s: torch.Tensor,
    s_g: torch.Tensor,
    alpha: torch.Tensor,
    prev_a: torch.Tensor,
    prev_tail: Optional[torch.Tensor],
    exec_steps: int,
    chunk: int,
) -> torch.Tensor:
    if mode == "bc_gaussian":
        mu, _ = m_cpu.cont_act(s, s_g - s, prev_a)
        return mu[0].clamp(-1.0, 1.0)
    if mode in ("gmm_direct", "gmm_te"):
        logits, means, _ = m_cpu.proposal(s, s_g)
        return means[0, int(logits[0].argmax())].clamp(-1.0, 1.0)
    if mode in ("flow_direct", "flow_te"):
        return f_cpu.sample(s, s_g, n_samples=1, n_steps=5, u_max=1.0, solver="heun", noise_scale=0.25)[0, 0]
    if mode in ("wxy_gmm_guarded", "wxy_gmm_te"):
        logits, means, _ = m_cpu.proposal(s, s_g)
        probs = torch.softmax(logits[0], dim=-1)
        best_idx = int(probs.argmax())
        valid_idx = torch.where(probs >= 0.05)[0]
        if len(valid_idx) == 0:
            valid_idx = torch.tensor([best_idx], device=s.device)
        cands = means[0, valid_idx].clamp(-1.0, 1.0)
        if cands.shape[0] == 1:
            return cands[0]
        best_i = _score_with_wxy_ensemble(
            m_cpu, s, s_g, alpha, cands, prev_tail=prev_tail, exec_steps=exec_steps, chunk=chunk
        )
        return cands[best_i]
    if mode in ("wxy_flow_guarded", "wxy_flow_te"):
        raw_cands = f_cpu.sample(
            s, s_g, n_samples=16, n_steps=5, u_max=1.0, solver="heun", noise_scale=0.35
        )[0]
        cands = filter_in_manifold(raw_cands, keep_k=8, knn=4)
        best_i = _score_with_wxy_ensemble(
            m_cpu, s, s_g, alpha, cands, prev_tail=prev_tail, exec_steps=exec_steps, chunk=chunk
        )
        return cands[best_i]
    raise ValueError(mode)


@torch.no_grad()
def eval_official_aloha(
    m: WXYJEPA,
    fusion: ProprioFusion,
    flow_head: TemporalFlowActionHead,
    sampler: AlohaChunkSampler,
    *,
    modes: List[str],
    chunk: int = 48,
    exec_steps: int = 16,
    n_episodes: int = 50,
    max_steps: int = 400,
    seed_start: int = 1000,
) -> Dict[str, Dict[str, float]]:
    m_cpu = m.to("cpu").eval()
    fu_cpu = fusion.to("cpu").eval()
    f_cpu = flow_head.to("cpu").eval()
    cy, cx = sampler.cy, sampler.cx
    s_g = m_cpu.enc_t(sampler.global_goal_obs_batch).mean(dim=0, keepdim=True)

    out: Dict[str, Dict[str, float]] = {}
    for mode in modes:
        env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos")
        max_rewards: List[float] = []
        successes: List[float] = []
        lifts: List[float] = []
        latencies_ms: List[float] = []
        use_te = mode.endswith("_te")
        mode_exec = (2 if "gmm" in mode else 4) if use_te else exec_steps

        for ep in range(n_episodes):
            obs, info = env.reset(seed=seed_start + ep)
            prev_img = _preprocess_frame(obs["pixels"]["top"], cy, cx).copy()
            prev_pos = sampler.norm_state(obs["agent_pos"])
            prev_a = torch.zeros(1, chunk * ACT_DIM)
            prev_tail: Optional[torch.Tensor] = None
            # ACT 风格指数加权时序集成缓冲区: all_time_actions[t_plan, t_exec]
            te_buf: List[Tuple[int, np.ndarray]] = []
            ep_max_r = 0.0
            ep_succ = False
            step_i = 0

            while step_i < max_steps:
                cur_img = _preprocess_frame(obs["pixels"]["top"], cy, cx)
                cur_pos = sampler.norm_state(obs["agent_pos"])
                cat = np.concatenate([prev_img, cur_img], axis=-1)
                o_t = torch.from_numpy(cat).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
                pos_t = torch.from_numpy(np.concatenate([prev_pos, cur_pos], axis=-1)).unsqueeze(0)

                t0 = time.perf_counter()
                s = fu_cpu(m_cpu.enc(o_t), pos_t)
                gf = m_cpu.goal_proj(s_g - s)
                alpha = m_cpu.meaning.alpha(s, gf)
                chosen = _select_action_chunk(
                    mode, m_cpu, f_cpu, s, s_g, alpha, prev_a, prev_tail, mode_exec, chunk
                )
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                prev_a = chosen.unsqueeze(0)
                chosen_seq = chosen.view(chunk, ACT_DIM)
                prev_tail = chosen_seq[mode_exec:].clone() if mode_exec < chunk else None
                chunk_actions = sampler.unnorm_action(chosen_seq.numpy())
                if use_te:
                    te_buf.append((step_i, chunk_actions))
                    # 只保留仍覆盖当前时间步的历史预测块
                    te_buf = [(t_p, arr) for (t_p, arr) in te_buf if t_p + chunk > step_i]

                done = False
                for k_step in range(mode_exec):
                    if step_i >= max_steps:
                        break
                    if use_te:
                        # 指数衰减加权融合所有覆盖 step_i 的预测块（ACT: k = 0.01）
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

                    prev_img = _preprocess_frame(obs["pixels"]["top"], cy, cx).copy()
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
            f"[eval:{mode:<18}] Succ(r>=4)={out[mode]['success_rate']:.3f} | "
            f"Lift(r>=2)={out[mode]['lift_rate']:.3f} | "
            f"MaxR={out[mode]['mean_max_reward']:.2f}±{out[mode]['std_max_reward']:.2f} | "
            f"CPU P50={p50:.2f}ms ({out[mode]['hz']:.0f}Hz)",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=32000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--chunk", type=int, default=48)
    ap.add_argument("--exec_steps", type=int, default=16)
    ap.add_argument("--latent_d", type=int, default=128)
    ap.add_argument("--n_ens", type=int, default=3)
    ap.add_argument("--eval_eps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_ckpt", default="")
    ap.add_argument("--load_ckpt", default="")
    ap.add_argument("--out", default="results/bench_gym_aloha_v4_te_s0.json")
    args = ap.parse_args()

    t_load = time.perf_counter()
    data = load_lerobot_aloha()
    sampler = AlohaChunkSampler(data, chunk=args.chunk, exec_steps=args.exec_steps)
    print(
        f"[data] lerobot/aloha_sim_transfer_cube_human loaded in {time.perf_counter() - t_load:.1f}s "
        f"(frames={len(sampler.valid)}, shape={sampler.frames.shape[1:]})",
        flush=True,
    )

    if args.load_ckpt:
        ckpt = torch.load(args.load_ckpt, map_location="cpu", weights_only=False)
        a_dim = sampler.chunk * ACT_DIM
        m = WXYJEPA(
            cin=6, obs=CROP_H, a_dim=a_dim, d=args.latent_d, metric="gauge",
            backbone="resnet_spatial", n_ens=args.n_ens, action_scale=1.0,
            pred_hidden=256, pred_norm=True, with_causal_self=True,
            with_cont_act=True, with_quasimetric=True, with_value_head=True,
            proposal_head="gmm", gmm_modes=4, gmm_hidden=512,
        )
        m.no_priv_state = True
        fusion = ProprioFusion(in_dim=ACT_DIM * 2, d=args.latent_d)
        flow_head = TemporalFlowActionHead(
            z_dim=args.latent_d, chunk=sampler.chunk, act_dim=ACT_DIM,
            channels=128, cond_dim=256, time_dim=64, use_goal=False,
        )
        m.load_state_dict(ckpt["m"], strict=False)
        fusion.load_state_dict(ckpt["fusion"])
        flow_head.load_state_dict(ckpt["flow"])
        t_info = ckpt.get("train_time", {"train_s": 0.0})
        print(f"[load_ckpt] {args.load_ckpt}", flush=True)
    else:
        m, fusion, flow_head, t_info = train_aloha_v4(
            sampler,
            device=torch.device(args.device),
            steps=args.steps,
            bs=args.bs,
            lr=args.lr,
            latent_d=args.latent_d,
            n_ens=args.n_ens,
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

    modes = ["gmm_direct", "gmm_te", "flow_direct", "flow_te", "wxy_gmm_te", "wxy_flow_te"]
    eval_res = eval_official_aloha(
        m,
        fusion,
        flow_head,
        sampler,
        modes=modes,
        chunk=args.chunk,
        exec_steps=args.exec_steps,
        n_episodes=args.eval_eps,
    )

    payload = {
        "benchmark": (
            "gym_aloha/AlohaTransferCube-v0 (3D MuJoCo 14-DoF) + "
            "lerobot/aloha_sim_transfer_cube_human (50 human demos) [WXY-JEPA v4]"
        ),
        "args": vars(args),
        "params_m": round(n_params / 1e6, 3),
        "train_time": t_info,
        "results": eval_res,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
