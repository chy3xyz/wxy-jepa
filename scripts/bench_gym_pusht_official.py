"""官方标准 gym-pusht (Pymunk 刚体物理) + lerobot/pusht (206 条人类演示) 同口径基准脚本 (v3 ResNet-SpatialSoftmax + EMA)。

完全对齐 Diffusion Policy / LeRobot / VQ-BeT 官方评测协议：
- 视觉骨干：WXYJEPA(backbone="resnet_spatial")（GroupNorm ResNet + SpatialSoftmax，精确保留 2D 关键点坐标）
- 数据增强：96x96 -> RandomCrop(84x84)（同轨迹帧一致偏移；评测使用 CenterCrop(84x84)）
- 动作表示：8 步绝对目标位置动作块（`chunk=8, a_dim=16`, Receding Horizon 每次执行前 4 步）
- 推理稳定：完整模型 EMA 权重（decay=0.995）+ 主模态低温流形采样防 OOD
- 评测环境：官方 `gym_pusht/PushT-v0`（50 局全新种子 1000..1049，每局最多 300 步）
"""

import argparse
import copy
import json
import os
import time
from typing import Dict, List, Tuple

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
    WXYJEPA,
    sigreg_isotropic_loss,
)
from wxyjepa.model import D as LATENT_D, vicreg


def make_coord_grid(hw: int = 84) -> torch.Tensor:
    lin = torch.linspace(-1.0, 1.0, hw)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    return torch.stack([xx, yy], dim=0)


def load_lerobot_pusht(cache_dir: str = "/tmp/wxy_pusht_data") -> Dict[str, np.ndarray]:
    pq_path = hf_hub_download("lerobot/pusht", "data/chunk-000/file-000.parquet", repo_type="dataset", local_dir=cache_dir)
    mp4_path = hf_hub_download("lerobot/pusht", "videos/observation.image/chunk-000/file-000.mp4", repo_type="dataset", local_dir=cache_dir)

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
    rem_steps = np.zeros(n, dtype=np.float32)
    best_global_idx = int(np.argmax(rewards))
    for e in np.unique(ep_idx):
        mask = np.where(ep_idx == e)[0]
        g_i = int(mask[np.argmax(rewards[mask])])
        ep_goal_idx[mask] = g_i
        rem_steps[mask] = np.maximum(0.0, (g_i - mask).astype(np.float32)) / 100.0

    return dict(
        frames=frames,
        actions=actions,
        states=states,
        ep_idx=ep_idx,
        rewards=rewards,
        ep_goal_idx=ep_goal_idx,
        rem_steps=rem_steps,
        best_global_idx=best_global_idx,
    )


class PushTChunkSampler:
    """采样 2 帧 RGB + RandomCrop(84) + CoordConv (cin=8)、双帧 agent_pos 与 K 步绝对位置动作块。"""

    def __init__(self, data: Dict[str, np.ndarray], chunk: int = 8, crop_hw: int = 84):
        self.frames = data["frames"]
        self.actions = data["actions"]
        self.states = data["states"]
        self.ep_idx = data["ep_idx"]
        self.rewards = data["rewards"]
        self.ep_goal_idx = data["ep_goal_idx"]
        self.rem_steps = data["rem_steps"]
        self.chunk = int(chunk)
        self.crop_hw = int(crop_hw)
        self.max_off = 96 - self.crop_hw
        self.center_off = self.max_off // 2
        self.coord_grid = make_coord_grid(self.crop_hw)

        valid = []
        n = len(self.ep_idx)
        for t in range(n - self.chunk):
            if self.ep_idx[t + self.chunk] == self.ep_idx[t]:
                valid.append(t)
        self.valid = np.asarray(valid, dtype=np.int64)

        prev = np.arange(n, dtype=np.int64) - 1
        prev[0] = 0
        ep_starts = np.where(np.diff(self.ep_idx, prepend=-1) != 0)[0]
        prev[ep_starts] = ep_starts
        self.prev_idx = prev

        # 全局标准目标帧（CenterCrop 84x84）
        g_idx = int(data["best_global_idx"])
        c0 = self.center_off
        g_img = self.frames[g_idx, c0 : c0 + self.crop_hw, c0 : c0 + self.crop_hw]
        g_cat = np.concatenate([g_img, g_img], axis=-1)
        g_rgb = torch.from_numpy(g_cat).permute(2, 0, 1).float().div_(255.0)
        self.global_goal_obs = torch.cat([g_rgb, self.coord_grid], dim=0)
        gp = self.states[g_idx] / 256.0 - 1.0
        self.global_goal_pos = torch.from_numpy(np.concatenate([gp, gp], axis=-1)).float()

    def _crop_stack(self, idx: np.ndarray, dy: np.ndarray, dx: np.ndarray) -> torch.Tensor:
        bs = len(idx)
        hw = self.crop_hw
        buf = np.empty((bs, hw, hw, 6), dtype=np.uint8)
        p_idx = self.prev_idx[idx]
        for i in range(bs):
            y0, x0 = int(dy[i]), int(dx[i])
            buf[i, :, :, :3] = self.frames[p_idx[i], y0 : y0 + hw, x0 : x0 + hw]
            buf[i, :, :, 3:] = self.frames[idx[i], y0 : y0 + hw, x0 : x0 + hw]
        rgb = torch.from_numpy(buf).permute(0, 3, 1, 2).float().div_(255.0)
        grid = self.coord_grid.unsqueeze(0).expand(bs, -1, -1, -1)
        return torch.cat([rgb, grid], dim=1)

    def batch(self, bs: int, rng: np.random.Generator, device: torch.device) -> Dict[str, torch.Tensor]:
        t = self.valid[rng.integers(0, len(self.valid), bs)]
        t_next = t + self.chunk
        dy = rng.integers(0, self.max_off + 1, bs)
        dx = rng.integers(0, self.max_off + 1, bs)
        o = self._crop_stack(t, dy, dx).to(device)
        o2 = self._crop_stack(t_next, dy, dx).to(device)
        og = self._crop_stack(self.ep_goal_idx[t], dy, dx).to(device)

        # 双帧本体坐标 [pos_{t-1}, pos_t] (4D) 显式给出推手瞬时速度
        p_prev = self.states[self.prev_idx[t]] / 256.0 - 1.0
        p_cur = self.states[t] / 256.0 - 1.0
        pos = torch.from_numpy(np.concatenate([p_prev, p_cur], axis=-1)).to(device)

        p2_prev = self.states[self.prev_idx[t_next]] / 256.0 - 1.0
        p2_cur = self.states[t_next] / 256.0 - 1.0
        pos2 = torch.from_numpy(np.concatenate([p2_prev, p2_cur], axis=-1)).to(device)

        pg = self.states[self.ep_goal_idx[t]] / 256.0 - 1.0
        pos_g = torch.from_numpy(np.concatenate([pg, pg], axis=-1)).to(device)

        a_chunks = np.empty((bs, self.chunk, 2), dtype=np.float32)
        for k in range(self.chunk):
            a_chunks[:, k] = np.clip(self.actions[t + k] / 256.0 - 1.0, -1.0, 1.0)
        a_flat = torch.from_numpy(a_chunks.reshape(bs, self.chunk * 2)).to(device)

        tp = self.prev_idx[t]
        prev_chunks = np.empty((bs, self.chunk, 2), dtype=np.float32)
        for k in range(self.chunk):
            tk = np.minimum(tp + k, len(self.actions) - 1)
            prev_chunks[:, k] = np.clip(self.actions[tk] / 256.0 - 1.0, -1.0, 1.0)
        prev_flat = torch.from_numpy(prev_chunks.reshape(bs, self.chunk * 2)).to(device)

        c1 = torch.from_numpy(self.rem_steps[t] + 0.5 * (1.0 - self.rewards[t])).to(device)
        c2 = torch.from_numpy(self.rem_steps[t_next] + 0.5 * (1.0 - self.rewards[t_next])).to(device)

        return dict(
            o=o, o2=o2, og=og, pos=pos, pos2=pos2, pos_g=pos_g,
            a=a_flat, prev_a=prev_flat, cost=c1, cost2=c2,
        )


class ProprioFusion(nn.Module):
    """将双帧 4D 推手坐标 [pos_{t-1}, pos_t] 残差融合进 WXYJEPA 64 维潜状态。"""

    def __init__(self, d: int = LATENT_D):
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


def train_wxy_official(
    sampler: PushTChunkSampler,
    *,
    device: torch.device,
    steps: int = 24000,
    bs: int = 64,
    lr: float = 8e-4,
    seed: int = 0,
) -> Tuple[WXYJEPA, ProprioFusion, FlowMatchingActionHead, Dict[str, float]]:
    """端到端联合训练 ResNetSpatial WXY-JEPA 三源世界模型 + EMA 推理副本。"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    a_dim = sampler.chunk * 2

    m = WXYJEPA(
        cin=8,
        obs=96,
        a_dim=a_dim,
        metric="gauge",
        backbone="resnet_spatial",
        with_causal_self=True,
        with_cont_act=True,
        with_quasimetric=True,
        with_value_head=True,
        proposal_head="gmm",
    ).to(device)
    m.no_priv_state = True
    fusion = ProprioFusion(LATENT_D).to(device)
    flow_head = FlowMatchingActionHead(z_dim=LATENT_D, a_dim=a_dim, hidden_dim=512).to(device)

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
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-5)

    print(f"[train] ResNetSpatial WXY-JEPA + EMA on {device} ({steps} steps, ~{steps*bs/len(sampler.valid):.1f} epochs)...", flush=True)
    t0 = time.perf_counter()

    for it in range(steps):
        b = sampler.batch(bs, rng, device)
        s_img = m.enc(b["o"])
        s = fusion(s_img, b["pos"])
        with torch.no_grad():
            s2_t = fusion(m.enc_t(b["o2"]), b["pos2"])
            sg = fusion(m.enc_t(b["og"]), b["pos_g"])
        s2_on = fusion(m.enc(b["o2"]), b["pos2"])

        # 1) 纯潜空间世界模型（无像素重构，靠 SIGReg + VICReg + act_idm + 反事实对比 + slow_feat）
        p = m.pred(s, b["a"])
        l_pred = F.mse_loss(p, s2_t)
        l_aidm = F.mse_loss(m.act_idm(torch.cat([s, s2_on], -1)), b["a"])

        perm = torch.randperm(bs, device=device)
        p_neg = m.pred(s.detach(), b["a"][perm])
        l_cf = F.relu((p - s2_t).pow(2).mean(dim=1) - (p_neg - s2_t).pow(2).mean(dim=1) + 0.08).mean()
        l_sig = sigreg_isotropic_loss(s)[0]
        l_v = vicreg(s)
        d_adj = (s2_on - s).norm(dim=-1)
        d_far = (s[perm].detach() - s).norm(dim=-1)
        l_sf = 0.25 * d_adj.pow(2).mean() + F.relu(d_adj - d_far + 0.5).mean()
        l_world = l_pred + 0.3 * l_aidm + 0.3 * l_cf + 0.15 * l_v + 0.05 * l_sig + 0.05 * l_sf

        # 2) 义层（长视界 cost-to-go 对齐）+ Quasimetric + GoalValueHead
        s_det = s.detach()
        p_det = p.detach()
        m.meaning.update_stats(s_det)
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
        l_val = F.smooth_l1_loss(m.value_head(s_det, sg), c1) + F.smooth_l1_loss(m.value_head(p_det, sg), c2)

        # 3) 三类动作块提议头联合塑形表征
        l_cont = m.cont_act.nll(s, sg - s, b["prev_a"], b["a"])
        l_gmm = m.proposal.loss(s, sg, b["a"])
        l_flow = flow_head.loss(s, sg, b["a"])

        loss = l_world + 0.5 * l_meaning + 0.2 * l_qm + 1.0 * l_val + 0.5 * l_cont + 0.5 * l_gmm + 1.5 * l_flow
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
def _sample_gmm_in_manifold(gmm, s: torch.Tensor, s_g: torch.Tensor, n_samples: int = 16) -> torch.Tensor:
    """只从 top-2 高概率主模态的低温邻域 (0.35*std) 采样，避免 OOD 噪声分量误导 pred。"""
    logits, means, log_stds = gmm(s, s_g)  # (1, M), (1, M, A), (1, M, A)
    top_k = min(2, logits.shape[-1])
    top_idx = logits[0].topk(top_k).indices
    cands = [means[0, idx].clamp(-1.0, 1.0) for idx in top_idx]
    stds = (log_stds[0].exp() * 0.35).clamp(max=0.08)
    probs = torch.softmax(logits[0, top_idx], dim=0)
    rem = max(0, n_samples - len(cands))
    if rem > 0:
        pick = top_idx[torch.multinomial(probs, rem, replacement=True)]
        noise = torch.randn(rem, means.shape[-1], device=s.device) * stds[pick]
        samples = (means[0, pick] + noise).clamp(-1.0, 1.0)
        cands.extend(list(samples))
    return torch.stack(cands[:n_samples], dim=0)


@torch.no_grad()
def eval_official_pusht(
    m: WXYJEPA,
    fusion: ProprioFusion,
    flow_head: FlowMatchingActionHead,
    sampler: PushTChunkSampler,
    *,
    modes: List[str],
    chunk: int = 8,
    exec_steps: int = 4,
    n_candidates: int = 16,
    n_episodes: int = 50,
    max_steps: int = 300,
    seed_start: int = 1000,
) -> Dict[str, Dict[str, float]]:
    m_cpu = m.to("cpu").eval()
    fu_cpu = fusion.to("cpu").eval()
    f_cpu = flow_head.to("cpu").eval()
    coord = sampler.coord_grid
    c0 = sampler.center_off
    hw = sampler.crop_hw
    s_g = fu_cpu(m_cpu.enc_t(sampler.global_goal_obs.unsqueeze(0)), sampler.global_goal_pos.unsqueeze(0))

    out: Dict[str, Dict[str, float]] = {}
    for mode in modes:
        env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
        max_rewards: List[float] = []
        successes: List[float] = []
        succ_85: List[float] = []
        latencies_ms: List[float] = []

        for ep in range(n_episodes):
            obs, info = env.reset(seed=seed_start + ep)
            prev_img = obs["pixels"][c0 : c0 + hw, c0 : c0 + hw].copy()
            prev_pos = (obs["agent_pos"].astype(np.float32) / 256.0) - 1.0
            prev_a = torch.zeros(1, chunk * 2)
            ep_max_r = 0.0
            ep_succ = False
            step_i = 0

            while step_i < max_steps:
                cur_img = obs["pixels"][c0 : c0 + hw, c0 : c0 + hw]
                cur_pos = (obs["agent_pos"].astype(np.float32) / 256.0) - 1.0
                cat = np.concatenate([prev_img, cur_img], axis=-1)
                rgb = torch.from_numpy(cat).permute(2, 0, 1).float().div_(255.0)
                o_t = torch.cat([rgb, coord], dim=0).unsqueeze(0)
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
                    chosen = f_cpu.sample(s, s_g, n_samples=1, n_steps=10, u_max=1.0)[0, 0]
                elif mode in ("wxy_gmm_guarded", "wxy_flow_guarded"):
                    if mode == "wxy_gmm_guarded":
                        cands = _sample_gmm_in_manifold(m_cpu.proposal, s, s_g, n_samples=n_candidates)
                    else:
                        cands = f_cpu.sample(s, s_g, n_samples=n_candidates, n_steps=10, u_max=1.0)[0]
                    k = cands.shape[0]
                    p = m_cpu.pred(s.expand(k, -1), cands)
                    sg_e = s_g.expand(k, -1)
                    c_m = m_cpu.meaning.dist(p, sg_e, alpha.expand(k, -1))
                    c_m = c_m / (c_m.mean() + 1e-6)
                    c_v = m_cpu.value_head(p, sg_e)
                    c_v = c_v / (c_v.mean() + 1e-6)
                    c_q = m_cpu.quasimetric.dist(p, sg_e)
                    c_q = c_q / (c_q.mean() + 1e-6)
                    score = 0.25 * c_m + 0.65 * c_v + 0.10 * c_q
                    chosen = cands[int(score.argmin())]
                else:
                    raise ValueError(mode)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                prev_a = chosen.unsqueeze(0)
                chunk_actions = ((chosen.view(chunk, 2).numpy() + 1.0) * 256.0).clip(0.0, 512.0)
                done = False
                for k_step in range(exec_steps):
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
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--exec_steps", type=int, default=4)
    ap.add_argument("--eval_eps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/bench_gym_pusht_official_resnet.json")
    args = ap.parse_args()

    t_load = time.perf_counter()
    data = load_lerobot_pusht()
    sampler = PushTChunkSampler(data, chunk=args.chunk, crop_hw=84)
    print(f"[data] lerobot/pusht loaded in {time.perf_counter() - t_load:.1f}s (valid_chunks={len(sampler.valid)})", flush=True)

    m, fusion, flow_head, t_info = train_wxy_official(
        sampler, device=torch.device(args.device), steps=args.steps, bs=args.bs, seed=args.seed
    )
    n_params = (
        sum(p.numel() for p in m.parameters())
        + sum(p.numel() for p in fusion.parameters())
        + sum(p.numel() for p in flow_head.parameters())
    )

    modes = ["bc_gaussian", "gmm_direct", "flow_direct", "wxy_gmm_guarded", "wxy_flow_guarded"]
    eval_res = eval_official_pusht(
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
        "benchmark": "gym_pusht/PushT-v0 (Pymunk) + lerobot/pusht (206 human demos) [ResNetSpatial + RandomCrop84 + EMA]",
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
