"""官方标准 gym-pusht (Pymunk 刚体物理) + lerobot/pusht (206 条人类演示) v4 对照基准脚本。

相对 v3 的核心算法改良（同 24,000 步预算、同 50 局种子 1000..1049 严格公平对照）：
1. [P0] 修复 Predictor 动作 20x 缩放硬编码 bug（action_scale=1.0 + LayerNorm + hidden=256）
2. [P0] 启用 n_ens=3 Bootstrap 预测器集成 + 悲观不确定性护栏（mean_cost + beta * epistemic_std）
3. [P0] GoalValueHead 负样本悲观校准（混入错位动作 + 近流形噪声动作），排序改用下界保护 z-score（消除除 mean 噪声放大）
4. [P0] 消除 s_g 的虚假推手终点偏置（仅编码视觉目标帧，推理期对 top-16 高分目标帧求均值）
5. [P0] 修复数据集截断 bug：保留每条演示末尾精对齐帧（末帧动作重复填充），对齐 chunk=16 / exec_steps=8 与 t_next=t+8
6. [P0] 1D Temporal U-Net Flow (TemporalFlowActionHead + FiLM + Heun 二阶 ODE + k-NN 流形密度过滤)
7. [P1] 扩宽潜空间至 d=128、解耦单峰 l_cont 梯度、移除 RandomCrop 下冗余 CoordConv、升级 8-mode 512 宽 GMM 与平滑低频扰动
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
import gym_pusht  # noqa: F401
from huggingface_hub import hf_hub_download
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

from wxyjepa import (
    FlowMatchingActionHead,
    TemporalFlowActionHead,
    WXYJEPA,
    filter_in_manifold,
    sigreg_isotropic_loss,
)
from wxyjepa.model import vicreg


def load_lerobot_pusht(cache_dir: str = "/tmp/wxy_pusht_data") -> Dict[str, np.ndarray]:
    pq_path = hf_hub_download(
        "lerobot/pusht", "data/chunk-000/file-000.parquet", repo_type="dataset", local_dir=cache_dir
    )
    mp4_path = hf_hub_download(
        "lerobot/pusht", "videos/observation.image/chunk-000/file-000.mp4", repo_type="dataset", local_dir=cache_dir
    )

    tbl = pq.read_table(pq_path)
    n = tbl.num_rows
    actions = np.asarray(tbl["action"].to_pylist(), dtype=np.float32)
    states = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32)
    ep_idx = np.asarray(tbl["episode_index"].to_pylist(), dtype=np.int64)
    rewards = np.asarray(tbl["next.reward"].to_pylist(), dtype=np.float32)

    cap = cv2.VideoCapture(mp4_path)
    frames = np.empty((n, 96, 96, 3), dtype=np.uint8)
    i = 0
    while i < n:
        ok, bgr = cap.read()
        if not ok:
            break
        frames[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    assert i == n, f"帧数不匹配: video={i}, parquet={n}"

    ep_goal_idx = np.zeros(n, dtype=np.int64)
    ep_end_idx = np.zeros(n, dtype=np.int64)
    rem_steps = np.zeros(n, dtype=np.float32)
    top_goal_indices: List[int] = []
    for e in np.unique(ep_idx):
        mask = np.where(ep_idx == e)[0]
        end_i = int(mask[-1])
        g_i = int(mask[np.argmax(rewards[mask])])
        ep_goal_idx[mask] = g_i
        ep_end_idx[mask] = end_i
        rem_steps[mask] = np.maximum(0.0, (g_i - mask).astype(np.float32)) / 100.0
        top_goal_indices.append(g_i)

    # 选出奖励最高的 16 个不同轨迹的终点帧，用于推理期边缘化推手位置
    top_goal_arr = np.asarray(top_goal_indices, dtype=np.int64)
    order = np.argsort(-rewards[top_goal_arr])
    top16_goals = top_goal_arr[order[:16]]

    return dict(
        frames=frames,
        actions=actions,
        states=states,
        ep_idx=ep_idx,
        rewards=rewards,
        ep_goal_idx=ep_goal_idx,
        ep_end_idx=ep_end_idx,
        rem_steps=rem_steps,
        top16_goals=top16_goals,
    )


class PushTChunkSamplerV4:
    """采样 2 帧 RGB + RandomCrop(84) (cin=6)、双帧 agent_pos 与 chunk 步动作块（保留末尾精对齐帧）。"""

    def __init__(
        self,
        data: Dict[str, np.ndarray],
        chunk: int = 16,
        exec_steps: int = 8,
        crop_hw: int = 84,
        truncate_ep: bool = False,
    ):
        self.frames = data["frames"]
        self.actions = data["actions"]
        self.states = data["states"]
        self.ep_idx = data["ep_idx"]
        self.rewards = data["rewards"]
        self.ep_goal_idx = data["ep_goal_idx"]
        self.ep_end_idx = data["ep_end_idx"]
        self.rem_steps = data["rem_steps"]
        self.chunk = int(chunk)
        self.exec_steps = int(exec_steps)
        self.crop_hw = int(crop_hw)
        self.max_off = 96 - self.crop_hw
        self.center_off = self.max_off // 2

        n = len(self.ep_idx)
        if truncate_ep:
            valid = [t for t in range(n - self.chunk) if self.ep_idx[t + self.chunk] == self.ep_idx[t]]
            self.valid = np.asarray(valid, dtype=np.int64)
        else:
            # 保留所有帧（含末尾精对齐段），越界索引按同轨迹末帧截断填充
            self.valid = np.arange(n, dtype=np.int64)

        prev = np.arange(n, dtype=np.int64) - 1
        prev[0] = 0
        ep_starts = np.where(np.diff(self.ep_idx, prepend=-1) != 0)[0]
        prev[ep_starts] = ep_starts
        self.prev_idx = prev

        # Top-16 高分目标帧（CenterCrop 84x84，纯视觉，不绑架推手位置）
        c0 = self.center_off
        g_list = []
        for g_idx in data["top16_goals"]:
            g_img = self.frames[int(g_idx), c0 : c0 + self.crop_hw, c0 : c0 + self.crop_hw]
            g_cat = np.concatenate([g_img, g_img], axis=-1)
            g_list.append(torch.from_numpy(g_cat).permute(2, 0, 1).float().div_(255.0))
        self.global_goal_obs_batch = torch.stack(g_list, dim=0)  # (16, 6, 84, 84)

    def _crop_stack(self, idx: np.ndarray, dy: np.ndarray, dx: np.ndarray) -> torch.Tensor:
        bs = len(idx)
        hw = self.crop_hw
        buf = np.empty((bs, hw, hw, 6), dtype=np.uint8)
        p_idx = self.prev_idx[idx]
        for i in range(bs):
            y0, x0 = int(dy[i]), int(dx[i])
            buf[i, :, :, :3] = self.frames[p_idx[i], y0 : y0 + hw, x0 : x0 + hw]
            buf[i, :, :, 3:] = self.frames[idx[i], y0 : y0 + hw, x0 : x0 + hw]
        return torch.from_numpy(buf).permute(0, 3, 1, 2).float().div_(255.0)

    def batch(self, bs: int, rng: np.random.Generator, device: torch.device) -> Dict[str, torch.Tensor]:
        t = self.valid[rng.integers(0, len(self.valid), bs)]
        ep_end = self.ep_end_idx[t]
        t_next = np.minimum(t + self.exec_steps, ep_end)

        dy = rng.integers(0, self.max_off + 1, bs)
        dx = rng.integers(0, self.max_off + 1, bs)
        o = self._crop_stack(t, dy, dx).to(device)
        o2 = self._crop_stack(t_next, dy, dx).to(device)
        og = self._crop_stack(self.ep_goal_idx[t], dy, dx).to(device)

        p_prev = self.states[self.prev_idx[t]] / 256.0 - 1.0
        p_cur = self.states[t] / 256.0 - 1.0
        pos = torch.from_numpy(np.concatenate([p_prev, p_cur], axis=-1)).to(device)

        p2_prev = self.states[self.prev_idx[t_next]] / 256.0 - 1.0
        p2_cur = self.states[t_next] / 256.0 - 1.0
        pos2 = torch.from_numpy(np.concatenate([p2_prev, p2_cur], axis=-1)).to(device)

        a_chunks = np.empty((bs, self.chunk, 2), dtype=np.float32)
        for k in range(self.chunk):
            tk = np.minimum(t + k, ep_end)
            a_chunks[:, k] = np.clip(self.actions[tk] / 256.0 - 1.0, -1.0, 1.0)
        a_flat = torch.from_numpy(a_chunks.reshape(bs, self.chunk * 2)).to(device)

        tp = self.prev_idx[t]
        prev_chunks = np.empty((bs, self.chunk, 2), dtype=np.float32)
        for k in range(self.chunk):
            tk = np.minimum(tp + k, ep_end)
            prev_chunks[:, k] = np.clip(self.actions[tk] / 256.0 - 1.0, -1.0, 1.0)
        prev_flat = torch.from_numpy(prev_chunks.reshape(bs, self.chunk * 2)).to(device)

        c1 = torch.from_numpy(self.rem_steps[t] + 0.5 * (1.0 - self.rewards[t])).to(device)
        c2 = torch.from_numpy(self.rem_steps[t_next] + 0.5 * (1.0 - self.rewards[t_next])).to(device)

        return dict(
            o=o, o2=o2, og=og, pos=pos, pos2=pos2,
            a=a_flat, prev_a=prev_flat, cost=c1, cost2=c2,
        )


class ProprioFusion(nn.Module):
    """将双帧 4D 推手坐标 [pos_{t-1}, pos_t] 残差融合进潜状态。"""

    def __init__(self, d: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, d))

    def forward(self, s_img: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return s_img + self.net(pos)


@torch.no_grad()
def _ema_update(ema_mod: nn.Module, cur_mod: nn.Module, decay: float = 0.995) -> None:
    for p_e, p_c in zip(ema_mod.parameters(), cur_mod.parameters()):
        p_e.mul_(decay).add_(p_c.detach(), alpha=1.0 - decay)
    for b_e, b_c in zip(ema_mod.buffers(), cur_mod.buffers()):
        b_e.copy_(b_c)


def _znorm_safe(x: torch.Tensor, min_std: float = 0.05) -> torch.Tensor:
    """下界保护标准化：避免近目标时所有候选值偏小导致除均值放大噪声。"""
    std = x.std(unbiased=False).clamp_min(min_std)
    return (x - x.mean()) / std


def _smooth_temporal_noise(n: int, chunk: int, act_dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """生成时间维平滑低频高斯扰动 (n, chunk * act_dim)，避免对角采样产生锯齿轨迹。"""
    raw = torch.randn(n, act_dim, chunk, device=device, dtype=dtype)
    kernel = torch.tensor([0.25, 0.5, 0.25], device=device, dtype=dtype).view(1, 1, 3).expand(act_dim, 1, 3)
    sm = F.conv1d(F.pad(raw, (1, 1), mode="replicate"), kernel, groups=act_dim)
    sm = F.conv1d(F.pad(sm, (1, 1), mode="replicate"), kernel, groups=act_dim)
    return sm.transpose(1, 2).reshape(n, chunk * act_dim)


def train_wxy_v4(
    sampler: PushTChunkSamplerV4,
    *,
    device: torch.device,
    steps: int = 24000,
    bs: int = 64,
    lr: float = 5e-4,
    warmup_steps: int = 1000,
    latent_d: int = 128,
    n_ens: int = 3,
    seed: int = 0,
    flat_flow: bool = False,
    old_world_guard: bool = False,
) -> Tuple[WXYJEPA, ProprioFusion, nn.Module, Dict[str, float]]:
    """端到端联合训练 v4 WXY-JEPA（修复 20x 动作缩放 + 3 集成预测器 + 悲观价值校准 + 1D Temporal Flow）。"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    a_dim = sampler.chunk * 2
    eff_ens = 1 if old_world_guard else n_ens
    eff_scale = 20.0 if old_world_guard else 1.0
    eff_pred_norm = not old_world_guard

    m = WXYJEPA(
        cin=6,
        obs=sampler.crop_hw,
        a_dim=a_dim,
        d=latent_d,
        metric="gauge",
        backbone="resnet_spatial",
        n_ens=eff_ens,
        action_scale=eff_scale,
        pred_hidden=192 if old_world_guard else 256,
        pred_norm=eff_pred_norm,
        with_causal_self=True,
        with_cont_act=True,
        with_quasimetric=True,
        with_value_head=True,
        proposal_head="gmm",
        gmm_modes=8,
        gmm_hidden=512,
    ).to(device)
    m.no_priv_state = True
    fusion = ProprioFusion(latent_d).to(device)
    if flat_flow:
        flow_head: nn.Module = FlowMatchingActionHead(z_dim=latent_d, a_dim=a_dim, hidden_dim=512).to(device)
    else:
        flow_head = TemporalFlowActionHead(
            z_dim=latent_d,
            chunk=sampler.chunk,
            act_dim=2,
            channels=96,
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
        f"[train:v4] d={latent_d}, n_ens={n_ens}, chunk={sampler.chunk}, exec={sampler.exec_steps} "
        f"on {device} ({steps} steps, ~{steps*bs/len(sampler.valid):.1f} epochs)...",
        flush=True,
    )
    t0 = time.perf_counter()

    for it in range(steps):
        b = sampler.batch(bs, rng, device)
        s_img = m.enc(b["o"])
        s = fusion(s_img, b["pos"])
        with torch.no_grad():
            s2_t = fusion(m.enc_t(b["o2"]), b["pos2"])
            # 纯视觉目标潜态，避免绑架推手终点坐标
            sg = m.enc_t(b["og"])
        s2_on = fusion(m.enc(b["o2"]), b["pos2"])

        # 构造混合负动作：一半批次错位动作（远 OOD）+ 一半近流形高斯扰动动作（防平滑幻觉）
        perm = torch.randperm(bs, device=device)
        half = bs // 2
        a_noisy = (b["a"] + 0.35 * torch.randn_like(b["a"])).clamp(-1.0, 1.0)
        a_neg = torch.cat([b["a"][perm[:half]], a_noisy[half:]], dim=0)

        # 1) 集成潜空间世界模型（Bootstrap 掩码保持成员认知多样性）
        ens_preds = m.predict_ensemble(s, b["a"])  # (M, B, D)
        p = ens_preds[0]
        ens_neg = m.predict_ensemble(s.detach(), a_neg)  # (M, B, D)

        l_pred_terms = []
        l_cf_terms = []
        for mi in range(ens_preds.shape[0]):
            if mi == 0:
                w_mask = torch.ones(bs, device=device)
            else:
                w_mask = (torch.rand(bs, device=device) < 0.8).float()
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

        # 2) 义层 + Quasimetric + 悲观负样本校准 GoalValueHead
        s_det = s.detach()
        p_det = p.detach()
        p_neg_det = ens_neg[0].detach()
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
        if old_world_guard:
            l_val = F.smooth_l1_loss(m.value_head(s_det, sg), c1) + F.smooth_l1_loss(m.value_head(p_det, sg), c2)
        else:
            l_val = F.smooth_l1_loss(m.value_head(s_det, sg), c1) + m.value_head.pessimistic_loss(
                p_det, p_neg_det, sg, c2, margin=0.20, neg_weight=0.5
            )

        # 3) 动作头：单峰 l_cont 解耦（不污染主干），多峰 GMM + 1D Temporal Flow 共同塑形
        l_cont = m.cont_act.nll(s_det, (sg - s_det), b["prev_a"], b["a"])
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
                f"gmm={l_gmm.item():.2f} flow={l_flow.item():.4f}",
                flush=True,
            )

    train_s = time.perf_counter() - t0
    return m_ema.eval(), fusion_ema.eval(), flow_ema.eval(), {"train_s": round(train_s, 1)}


@torch.no_grad()
def _sample_gmm_smooth(
    gmm, s: torch.Tensor, s_g: torch.Tensor, chunk: int, n_samples: int = 16
) -> torch.Tensor:
    """从 top-3 高概率主模态 + 时间平滑低频扰动生成流形内候选动作块。"""
    logits, means, log_stds = gmm(s, s_g)  # (1, M), (1, M, A), (1, M, A)
    top_k = min(3, logits.shape[-1])
    top_idx = logits[0].topk(top_k).indices
    cands = [means[0, idx].clamp(-1.0, 1.0) for idx in top_idx]
    stds = (log_stds[0].exp() * 0.40).clamp(max=0.09)
    probs = torch.softmax(logits[0, top_idx], dim=0)
    rem = max(0, n_samples - len(cands))
    if rem > 0:
        pick = top_idx[torch.multinomial(probs, rem, replacement=True)]
        noise = _smooth_temporal_noise(rem, chunk, 2, s.device, s.dtype) * stds[pick]
        samples = (means[0, pick] + noise).clamp(-1.0, 1.0)
        cands.extend(list(samples))
    return torch.stack(cands[:n_samples], dim=0)


@torch.no_grad()
def _score_with_wxy_ensemble(
    m_cpu: WXYJEPA,
    s: torch.Tensor,
    s_g: torch.Tensor,
    alpha: torch.Tensor,
    cands: torch.Tensor,
    prev_tail: Optional[torch.Tensor] = None,
    exec_steps: int = 8,
    chunk: int = 16,
) -> int:
    """用 3 集成预测器 + 悲观不确定性惩罚 + 安全 z-score 对候选动作块择优。"""
    k = cands.shape[0]
    s_exp = s.expand(k, -1)
    sg_exp = s_g.expand(k, -1)
    al_exp = alpha.expand(k, -1)

    ens_p = m_cpu.predict_ensemble(s_exp, cands)  # (M, K, D)
    m_cnt = ens_p.shape[0]

    v_all = torch.stack([m_cpu.value_head(ens_p[i], sg_exp) for i in range(m_cnt)], dim=0)  # (M, K)
    d_all = torch.stack([m_cpu.meaning.dist(ens_p[i], sg_exp, al_exp) for i in range(m_cnt)], dim=0)  # (M, K)
    c_q = m_cpu.quasimetric.dist(ens_p[0], sg_exp)  # (K,)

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

    # 轻量模态连贯性 tie-breaker（防止左右绕行反复横跳，但不强行平均双模态）
    if prev_tail is not None and exec_steps < chunk:
        overlap = chunk - exec_steps
        cur_head = cands.view(k, chunk, 2)[:, :overlap]
        cont_dist = (cur_head - prev_tail.unsqueeze(0)).pow(2).mean(dim=(1, 2)).sqrt()
        score = score + 0.08 * _znorm_safe(cont_dist, 0.05)

    return int(score.argmin())


@torch.no_grad()
def eval_official_pusht_v4(
    m: WXYJEPA,
    fusion: ProprioFusion,
    flow_head: nn.Module,
    sampler: PushTChunkSamplerV4,
    *,
    modes: List[str],
    chunk: int = 16,
    exec_steps: int = 8,
    n_episodes: int = 50,
    max_steps: int = 300,
    seed_start: int = 1000,
    flat_flow: bool = False,
    old_world_guard: bool = False,
) -> Dict[str, Dict[str, float]]:
    m_cpu = m.to("cpu").eval()
    fu_cpu = fusion.to("cpu").eval()
    f_cpu = flow_head.to("cpu").eval()
    c0 = sampler.center_off
    hw = sampler.crop_hw
    # Top-16 视觉目标潜态均值（零推手位置偏置）
    s_g = m_cpu.enc_t(sampler.global_goal_obs_batch).mean(dim=0, keepdim=True)
    flow_solver = "euler" if flat_flow else "heun"
    flow_steps = 10 if flat_flow else 5
    flow_noise = 1.0 if (flat_flow or old_world_guard) else 0.85

    out: Dict[str, Dict[str, float]] = {}
    for mode in modes:
        env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
        max_rewards: List[float] = []
        successes: List[float] = []
        succ_85: List[float] = []
        latencies_ms: List[float] = []
        mode_exec = 4 if mode == "flow_te" else exec_steps

        for ep in range(n_episodes):
            obs, info = env.reset(seed=seed_start + ep)
            prev_img = obs["pixels"][c0 : c0 + hw, c0 : c0 + hw].copy()
            prev_pos = (obs["agent_pos"].astype(np.float32) / 256.0) - 1.0
            prev_a = torch.zeros(1, chunk * 2)
            prev_tail: Optional[torch.Tensor] = None
            ep_max_r = 0.0
            ep_succ = False
            step_i = 0

            while step_i < max_steps:
                cur_img = obs["pixels"][c0 : c0 + hw, c0 : c0 + hw]
                cur_pos = (obs["agent_pos"].astype(np.float32) / 256.0) - 1.0
                cat = np.concatenate([prev_img, cur_img], axis=-1)
                o_t = torch.from_numpy(cat).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
                pos_t = torch.from_numpy(np.concatenate([prev_pos, cur_pos], axis=-1)).unsqueeze(0)

                t0 = time.perf_counter()
                s = fu_cpu(m_cpu.enc(o_t), pos_t)
                gf = m_cpu.goal_proj(s_g - s)
                alpha = m_cpu.meaning.alpha(s, gf)

                if mode == "bc_gaussian":
                    mu, _ = m_cpu.cont_act(s, s_g - s, prev_a)
                    chosen = mu[0].clamp(-1.0, 1.0)
                elif mode == "gmm_direct":
                    logits, means, _ = m_cpu.proposal(s, s_g)
                    chosen = means[0, int(logits[0].argmax())].clamp(-1.0, 1.0)
                elif mode == "flow_direct":
                    chosen = f_cpu.sample(
                        s, s_g, n_samples=1, n_steps=flow_steps, u_max=1.0, solver=flow_solver, noise_scale=flow_noise
                    )[0, 0]
                elif mode == "flow_te":
                    chosen = f_cpu.sample(
                        s, s_g, n_samples=1, n_steps=flow_steps, u_max=1.0, solver=flow_solver, noise_scale=flow_noise
                    )[0, 0]
                    # 相似度门控时序集成：仅同模态平滑融合，双模态切换时绝不做均值折中
                    if prev_tail is not None:
                        cur_seq = chosen.view(chunk, 2).clone()
                        ov = min(prev_tail.shape[0], chunk)
                        if float((cur_seq[:ov] - prev_tail[:ov]).norm(dim=-1).mean()) < 0.25:
                            cur_seq[:ov] = 0.65 * cur_seq[:ov] + 0.35 * prev_tail[:ov]
                            chosen = cur_seq.reshape(-1)
                elif mode == "wxy_gmm_guarded":
                    cands = _sample_gmm_smooth(m_cpu.proposal, s, s_g, chunk=chunk, n_samples=16)
                    best_i = _score_with_wxy_ensemble(
                        m_cpu, s, s_g, alpha, cands, prev_tail=prev_tail, exec_steps=mode_exec, chunk=chunk
                    )
                    chosen = cands[best_i]
                elif mode == "wxy_flow_guarded":
                    raw_cands = f_cpu.sample(
                        s,
                        s_g,
                        n_samples=16,
                        n_steps=flow_steps,
                        u_max=1.0,
                        solver=flow_solver,
                        noise_scale=1.0 if old_world_guard else 0.80,
                    )[0]
                    cands = raw_cands if old_world_guard else filter_in_manifold(raw_cands, keep_k=8, knn=4)
                    best_i = _score_with_wxy_ensemble(
                        m_cpu, s, s_g, alpha, cands, prev_tail=prev_tail, exec_steps=mode_exec, chunk=chunk
                    )
                    chosen = cands[best_i]
                else:
                    raise ValueError(mode)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                prev_a = chosen.unsqueeze(0)
                chosen_seq = chosen.view(chunk, 2)
                prev_tail = chosen_seq[mode_exec:].clone() if mode_exec < chunk else None
                chunk_actions = ((chosen_seq.numpy() + 1.0) * 256.0).clip(0.0, 512.0)

                done = False
                for k_step in range(mode_exec):
                    if step_i >= max_steps:
                        break
                    prev_img = obs["pixels"][c0 : c0 + hw, c0 : c0 + hw].copy()
                    prev_pos = (obs["agent_pos"].astype(np.float32) / 256.0) - 1.0
                    obs, reward, terminated, truncated, info = env.step(chunk_actions[k_step].astype(np.float32))
                    step_i += 1
                    r_val = float(reward)
                    if r_val > ep_max_r:
                        ep_max_r = r_val
                    if bool(info.get("is_success", False)) or r_val >= 0.95:
                        ep_succ = True
                    if terminated or truncated:
                        done = True
                        break
                if done:
                    break

            max_rewards.append(ep_max_r)
            successes.append(1.0 if ep_succ else 0.0)
            succ_85.append(1.0 if ep_max_r >= 0.85 else 0.0)

        env.close()
        p50 = float(np.percentile(latencies_ms, 50))
        p99 = float(np.percentile(latencies_ms, 99))
        out[mode] = {
            "mean_max_reward": round(float(np.mean(max_rewards)), 4),
            "std_max_reward": round(float(np.std(max_rewards)), 4),
            "success_rate": round(float(np.mean(successes)), 4),
            "success_at_085": round(float(np.mean(succ_85)), 4),
            "p50_ms": round(p50, 2),
            "p99_ms": round(p99, 2),
            "hz": round(1000.0 / max(p50, 1e-6), 1),
        }
        print(
            f"[eval:{mode:<18}] MeanMaxReward={out[mode]['mean_max_reward']:.3f}±{out[mode]['std_max_reward']:.3f} | "
            f"Succ(>=0.95)={out[mode]['success_rate']:.3f} | Succ(>=0.85)={out[mode]['success_at_085']:.3f} | "
            f"CPU P50={p50:.2f}ms ({out[mode]['hz']:.0f}Hz)",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--exec_steps", type=int, default=8)
    ap.add_argument("--latent_d", type=int, default=128)
    ap.add_argument("--n_ens", type=int, default=3)
    ap.add_argument("--eval_eps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ablate_truncate_ep", action="store_true")
    ap.add_argument("--ablate_short_chunk", action="store_true")
    ap.add_argument("--ablate_flat_flow", action="store_true")
    ap.add_argument("--ablate_world_guard", action="store_true")
    ap.add_argument("--out", default="results/bench_gym_pusht_v4_s0.json")
    args = ap.parse_args()
    if args.ablate_short_chunk:
        args.chunk = 8
        args.exec_steps = 4

    t_load = time.perf_counter()
    data = load_lerobot_pusht()
    sampler = PushTChunkSamplerV4(
        data,
        chunk=args.chunk,
        exec_steps=args.exec_steps,
        crop_hw=84,
        truncate_ep=args.ablate_truncate_ep,
    )
    print(
        f"[data] lerobot/pusht loaded in {time.perf_counter() - t_load:.1f}s "
        f"(valid_chunks={len(sampler.valid)}, top16_goals={len(sampler.global_goal_obs_batch)})",
        flush=True,
    )

    m, fusion, flow_head, t_info = train_wxy_v4(
        sampler,
        device=torch.device(args.device),
        steps=args.steps,
        bs=args.bs,
        lr=args.lr,
        latent_d=args.latent_d,
        n_ens=args.n_ens,
        seed=args.seed,
        flat_flow=args.ablate_flat_flow,
        old_world_guard=args.ablate_world_guard,
    )
    n_params = (
        sum(p.numel() for p in m.parameters())
        + sum(p.numel() for p in fusion.parameters())
        + sum(p.numel() for p in flow_head.parameters())
    )

    modes = ["gmm_direct", "flow_direct", "wxy_gmm_guarded", "wxy_flow_guarded"]
    eval_res = eval_official_pusht_v4(
        m,
        fusion,
        flow_head,
        sampler,
        modes=modes,
        chunk=args.chunk,
        exec_steps=args.exec_steps,
        n_episodes=args.eval_eps,
        flat_flow=args.ablate_flat_flow,
        old_world_guard=args.ablate_world_guard,
    )

    payload = {
        "benchmark": (
            "gym_pusht/PushT-v0 (Pymunk) + lerobot/pusht (206 human demos) "
            "[v4: d128 + action_scale=1 + n_ens=3 + pessimistic_val + TemporalFlow1D + full-ep]"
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
