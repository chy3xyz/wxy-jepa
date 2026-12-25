"""ALOHA v7 三源协同控制（3D FSQ 象层阶段符号 + 卡死破僵 + CausalTemporalPredictor 多步潜空间 MPC）。

在已保存的 ALOHA v6 预训练权重（aloha_v6_pretrained_s{0,1,2}.pt）上进行严格同表征的受控对比：
1. 离线一次性预编码 20,000 帧潜轨迹 S ∈ R^{20000×192}（~15 秒 MPS），并零特权自监督提取 5 个双臂接触阶段标签；
2. 在潜空间高速训练 ContinuousFormLayer（FSQ 16×16 商码 + 连续动作 Σ + Lift + 5 阶段头）
   与 CausalTemporalPredictor（3-chunk 自回归多步 rollout 训练，消除长时程分布漂移）；
3. 同一视觉表征与 Flow 头下严格评测 5 个策略（支持标准集 seeds 1000..1049 与全新 Holdout 集 seeds 2000..2049）：
   - flow_e24        : 纯 Flow 基线（无世界模型）
   - wxy_1step       : 物 + 义 1-step 悲观护栏（对应 v6 基线）
   - wxy_form_1step  : 物 + 象 + 义 1-step（FSQ 阶段推进 + 对易子 u_form + 符号卡死破僵）
   - wxy_tri_mpc_h2  : 完整三源 + CausalTemporalPredictor 2-chunk (0.96s) 多步潜空间 MPC
   - wxy_tri_mpc_h3  : 完整三源 + CausalTemporalPredictor 3-chunk (1.44s) 多步潜空间 MPC
"""

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import gym_aloha  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F

from scripts.bench_gym_aloha_v6_pretrained import (
    ACT_DIM,
    AlohaPretrainedSampler,
    _build_models,
    _preprocess_hi,
    load_lerobot_aloha_hi,
)
from wxyjepa import (
    CausalTemporalPredictor,
    ContinuousFormLayer,
    MultiStepLatentMPC,
    extract_aloha_contact_phases,
)


@torch.no_grad()
def precompute_latent_trajectories(
    m,
    fusion,
    sampler: AlohaPretrainedSampler,
    device: torch.device,
    bs: int = 128,
) -> Dict[str, np.ndarray]:
    """用已收敛的预训练编码器一次性提取全部 20,000 帧潜状态 S ∈ R^{N×D}。"""
    m_dev = m.to(device).eval()
    fu_dev = fusion.to(device).eval()
    n = len(sampler.valid)
    d = m_dev.d
    latents = np.empty((n, d), dtype=np.float32)

    dy = np.full(bs, sampler.cy, dtype=np.int64)
    dx = np.full(bs, sampler.cx, dtype=np.int64)
    for start in range(0, n, bs):
        end = min(n, start + bs)
        idx = np.arange(start, end, dtype=np.int64)
        cur_bs = len(idx)
        o = sampler._crop_single(idx, dy[:cur_bs], dx[:cur_bs]).to(device)
        pos = torch.from_numpy(
            np.concatenate([sampler.states_norm[sampler.prev_idx[idx]], sampler.states_norm[idx]], axis=-1)
        ).to(device)
        s = fu_dev(m_dev.enc(o), pos)
        latents[start:end] = s.cpu().numpy()

    phases = extract_aloha_contact_phases(sampler.states, sampler.rem_steps)
    m_dev.to("cpu")
    fu_dev.to("cpu")
    return {"latents": latents, "phases": phases}


def _sample_action_chunks(sampler: AlohaPretrainedSampler, t_idx: np.ndarray) -> np.ndarray:
    bs = len(t_idx)
    ep_end = sampler.ep_end_idx[t_idx]
    chunks = np.empty((bs, sampler.chunk, ACT_DIM), dtype=np.float32)
    for k in range(sampler.chunk):
        tk = np.minimum(t_idx + k, ep_end)
        chunks[:, k] = sampler.actions_norm[tk]
    return chunks.reshape(bs, sampler.chunk * ACT_DIM)


def train_form_and_temporal(
    latents_np: np.ndarray,
    phases_np: np.ndarray,
    sampler: AlohaPretrainedSampler,
    *,
    device: torch.device,
    exec_steps: int = 24,
    steps: int = 5000,
    bs: int = 128,
    lr: float = 5e-4,
    seed: int = 0,
) -> Tuple[ContinuousFormLayer, CausalTemporalPredictor, Dict[str, float]]:
    """在预编码潜轨迹上高速联合训练 3D 连续象层与 3-chunk 多步因果时序预测器。"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    n, z_dim = latents_np.shape
    a_dim = sampler.chunk * ACT_DIM
    latents_t = torch.from_numpy(latents_np).to(device)
    phases_t = torch.from_numpy(phases_np).to(device)

    form = ContinuousFormLayer(z_dim=z_dim, a_dim=a_dim, zd=16, levels=16, n_phases=5, hidden=256).to(device)
    tpred = CausalTemporalPredictor(
        z_dim=z_dim, a_dim=a_dim, d_model=192, n_heads=4, n_layers=2, max_ctx=6, dropout=0.05
    ).to(device)

    opt_form = torch.optim.AdamW(form.parameters(), lr=lr, weight_decay=1e-4)
    opt_tp = torch.optim.AdamW(tpred.parameters(), lr=lr, weight_decay=1e-4)
    sched_form = torch.optim.lr_scheduler.CosineAnnealingLR(opt_form, T_max=steps, eta_min=lr * 0.05)
    sched_tp = torch.optim.lr_scheduler.CosineAnnealingLR(opt_tp, T_max=steps, eta_min=lr * 0.05)

    t0 = time.perf_counter()
    last_form_met: Dict[str, float] = {}
    last_tp_loss = 0.0

    for it in range(steps):
        t0_idx = rng.integers(0, n, bs)
        ep_end = sampler.ep_end_idx[t0_idx]
        t1_idx = np.minimum(t0_idx + exec_steps, ep_end)
        t2_idx = np.minimum(t1_idx + exec_steps, ep_end)
        t3_idx = np.minimum(t2_idx + exec_steps, ep_end)

        s0 = latents_t[t0_idx]
        s1 = latents_t[t1_idx]
        s2 = latents_t[t2_idx]
        s3 = latents_t[t3_idx]

        a0 = torch.from_numpy(_sample_action_chunks(sampler, t0_idx)).to(device)
        a1 = torch.from_numpy(_sample_action_chunks(sampler, t1_idx)).to(device)
        a2 = torch.from_numpy(_sample_action_chunks(sampler, t2_idx)).to(device)

        # 1) 训练 3D 连续动作象层（含负动作反事实对比 + 5 阶段接触符号）
        perm = torch.randperm(bs, device=device)
        a_neg = torch.cat([a0[perm[: bs // 2]], (a0[bs // 2 :] + 0.30 * torch.randn_like(a0[bs // 2 :])).clamp(-1, 1)], dim=0)
        l_form, last_form_met = form.loss(s0, a0, s1, phases_t[t0_idx], phases_t[t1_idx], a_neg=a_neg)
        opt_form.zero_grad(set_to_none=True)
        l_form.backward()
        torch.nn.utils.clip_grad_norm_(form.parameters(), 1.0)
        opt_form.step()
        sched_form.step()

        # 2) 训练 CausalTemporalPredictor：3-chunk 自回归多步 rollout 损失
        # 带轻微潜噪声（0.02）提升闭环自回归鲁棒性
        s0_noisy = s0 + 0.02 * torch.randn_like(s0)
        a_seq = torch.stack([a0, a1, a2], dim=1)  # (B, 3, a_dim)
        traj_pred = tpred.rollout(s0_noisy.unsqueeze(1), a_seq)  # (B, 3, D)
        l_tp = (
            F.mse_loss(traj_pred[:, 0], s1)
            + 0.85 * F.mse_loss(traj_pred[:, 1], s2)
            + 0.70 * F.mse_loss(traj_pred[:, 2], s3)
        )
        opt_tp.zero_grad(set_to_none=True)
        l_tp.backward()
        torch.nn.utils.clip_grad_norm_(tpred.parameters(), 1.0)
        opt_tp.step()
        sched_tp.step()
        last_tp_loss = float(l_tp.item())

        if (it + 1) % 1000 == 0 or (steps < 1000 and (it + 1) == steps):
            print(
                f"  [latent-train {it+1}/{steps}] form={last_form_met['loss']:.4f} "
                f"(phase_acc={last_form_met['phase_acc']:.3f}, comm={last_form_met['comm']:.4f}) | "
                f"tp_3step={last_tp_loss:.4f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    # 统计 FSQ 码本活跃度（全数据集）
    with torch.no_grad():
        form.eval()
        z_all = form.fsq.quantize(latents_t)
        unique_codes = len(torch.unique(z_all, dim=0))
        phase_acc_all = float((form.phase_logits(z_all).argmax(dim=-1) == phases_t).float().mean().item())

    info = {
        "train_s": round(time.perf_counter() - t0, 1),
        "phase_acc_all": round(phase_acc_all, 4),
        "unique_fsq_codes": int(unique_codes),
        "final_tp_3step_mse": round(last_tp_loss, 5),
        "final_form_comm_mse": round(last_form_met.get("comm", 0.0), 5),
    }
    return form.to("cpu").eval(), tpred.to("cpu").eval(), info


def _apply_ood_obs(img_u8: np.ndarray, ood_mode: str, rng: np.random.Generator) -> np.ndarray:
    """对中心裁剪后的 160x216 uint8 RGB 施加确定性可复现的 OOD 视觉扰动。"""
    if ood_mode == "none" or ood_mode == "action_drop":
        return img_u8
    img = img_u8.astype(np.float32) / 255.0
    h, w, _ = img.shape
    if ood_mode == "occlusion":
        # 随机遮挡 25% 图像面积（0.5H x 0.5W 方块）
        bh, bw = h // 2, w // 2
        y0 = int(rng.integers(0, h - bh + 1))
        x0 = int(rng.integers(0, w - bw + 1))
        img[y0 : y0 + bh, x0 : x0 + bw] = 0.0
    elif ood_mode == "sensor_noise":
        # 剧烈光照漂移 + 高斯传感器噪声
        gain = 0.65 if rng.random() < 0.5 else 1.35
        noise = rng.normal(0.0, 0.12, size=img.shape).astype(np.float32)
        img = np.clip(img * gain + noise, 0.0, 1.0)
    else:
        raise ValueError(f"Unknown ood_mode: {ood_mode}")
    return (img * 255.0).round().astype(np.uint8)


def _compute_auroc(scores_clean: List[float], scores_ood: List[float]) -> float:
    """无依赖精确计算 Clean (0) vs OOD (1) 的 ROC-AUC。"""
    y_true = np.array([0] * len(scores_clean) + [1] * len(scores_ood), dtype=np.int64)
    y_score = np.array(scores_clean + scores_ood, dtype=np.float64)
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    n0 = float(len(scores_clean))
    n1 = float(len(scores_ood))
    if n0 == 0 or n1 == 0:
        return 0.5
    sum_ranks_1 = float(ranks[y_true == 1].sum())
    return float((sum_ranks_1 - n1 * (n1 + 1.0) / 2.0) / (n0 * n1))


@torch.no_grad()
def eval_ood_detection_auroc(
    m,
    fusion,
    flow_head,
    form: ContinuousFormLayer,
    sampler: AlohaPretrainedSampler,
    *,
    ood_mode: str,
    n_samples: int = 200,
    seed: int = 42,
) -> Dict[str, float]:
    """量化三源不确定性（u_ens, u_form, u_combined）在 Clean vs OOD 帧上的自动检测 AUROC。"""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sampler.valid), n_samples)
    m_cpu, fu_cpu, f_cpu, form_cpu = m.to("cpu").eval(), fusion.to("cpu").eval(), flow_head.to("cpu").eval(), form.to("cpu").eval()
    s_g = m_cpu.enc_t(sampler.global_goal_obs_batch).mean(dim=0, keepdim=True)
    cy, cx = sampler.cy, sampler.cx

    u_ens_c, u_form_c, u_tot_c = [], [], []
    u_ens_o, u_form_o, u_tot_o = [], [], []

    for i in idx:
        raw_img = np.array(sampler.frames[int(i), cy : cy + 160, cx : cx + 216], copy=True)
        ood_img = _apply_ood_obs(raw_img, ood_mode, rng)
        pos_t = torch.from_numpy(
            np.concatenate([sampler.states_norm[sampler.prev_idx[int(i)]], sampler.states_norm[int(i)]], -1)
        ).unsqueeze(0)

        for img, bucket in ((raw_img, (u_ens_c, u_form_c, u_tot_c)), (ood_img, (u_ens_o, u_form_o, u_tot_o))):
            o_t = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
            s = fu_cpu(m_cpu.enc(o_t), pos_t)
            a_cand = f_cpu.sample(s, s_g, n_samples=1, n_steps=5, u_max=1.0, solver="heun", noise_scale=0.0)[0]
            ens_p = m_cpu.predict_ensemble(s, a_cand)
            u_ens = float(ens_p.std(dim=0, unbiased=False).norm(dim=-1).item())
            z_cur = form_cpu.fsq.quantize(s)
            z_nxt = form_cpu.predict_next_form(z_cur, a_cand)
            u_form = float(form_cpu.commutator_error(ens_p[0], z_nxt).item())
            bucket[0].append(u_ens)
            bucket[1].append(u_form)
            bucket[2].append(u_ens + 2.0 * u_form)

    return {
        "auroc_u_ens": round(_compute_auroc(u_ens_c, u_ens_o), 4),
        "auroc_u_form": round(_compute_auroc(u_form_c, u_form_o), 4),
        "auroc_u_combined": round(_compute_auroc(u_tot_c, u_tot_o), 4),
        "mean_u_form_clean": round(float(np.mean(u_form_c)), 4),
        "mean_u_form_ood": round(float(np.mean(u_form_o)), 4),
    }


@torch.no_grad()
def eval_tri_mpc(
    m,
    fusion,
    flow_head,
    form: ContinuousFormLayer,
    tpred: CausalTemporalPredictor,
    sampler: AlohaPretrainedSampler,
    *,
    modes: List[str],
    chunk: int = 48,
    exec_steps: int = 24,
    n_episodes: int = 50,
    max_steps: int = 400,
    seed_start: int = 1000,
    ood_mode: str = "none",
) -> Dict[str, Dict[str, float]]:
    m_cpu = m.to("cpu").eval()
    fu_cpu = fusion.to("cpu").eval()
    f_cpu = flow_head.to("cpu").eval()
    form_cpu = form.to("cpu").eval()
    tp_cpu = tpred.to("cpu").eval()

    cy, cx = sampler.cy, sampler.cx
    s_g = m_cpu.enc_t(sampler.global_goal_obs_batch).mean(dim=0, keepdim=True)

    out: Dict[str, Dict[str, float]] = {}
    for mode in modes:
        env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos")
        mpc = MultiStepLatentMPC(
            m_cpu, f_cpu, form_layer=form_cpu, temporal_pred=tp_cpu,
            chunk=chunk, act_dim=ACT_DIM, horizon=2, gamma=0.85,
        )
        max_rewards, successes, lifts, latencies_ms = [], [], [], []

        for ep in range(n_episodes):
            ep_rng = np.random.default_rng(seed_start + ep + 77777)
            obs, info = env.reset(seed=seed_start + ep)
            mpc.reset()
            prev_pos = sampler.norm_state(obs["agent_pos"])
            prev_tail: Optional[torch.Tensor] = None
            last_exec_act = obs["agent_pos"].astype(np.float32).copy()
            ep_max_r, ep_succ, step_i = 0.0, False, 0

            while step_i < max_steps:
                cur_img = _apply_ood_obs(_preprocess_hi(obs["pixels"]["top"], cy, cx), ood_mode, ep_rng)
                cur_pos = sampler.norm_state(obs["agent_pos"])
                o_t = torch.from_numpy(cur_img).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
                pos_t = torch.from_numpy(np.concatenate([prev_pos, cur_pos], -1)).unsqueeze(0)

                t0 = time.perf_counter()
                s = fu_cpu(m_cpu.enc(o_t), pos_t)
                gf = m_cpu.goal_proj(s_g - s)
                alpha = m_cpu.meaning.alpha(s, gf)

                if mode == "flow_e24":
                    chosen = f_cpu.sample(
                        s, s_g, n_samples=1, n_steps=5, u_max=1.0, solver="heun", noise_scale=0.20
                    )[0, 0]
                elif mode == "wxy_1step":
                    chosen = mpc.select_action(
                        s, s_g, alpha, prev_tail=prev_tail, exec_steps=exec_steps,
                        noise_scale=0.20, use_form=False, horizon=1,
                    )
                elif mode == "wxy_form_1step":
                    chosen = mpc.select_action(
                        s, s_g, alpha, prev_tail=prev_tail, exec_steps=exec_steps,
                        noise_scale=0.20, use_form=True, horizon=1,
                    )
                elif mode == "wxy_tri_mpc_h2":
                    chosen = mpc.select_action(
                        s, s_g, alpha, prev_tail=prev_tail, exec_steps=exec_steps,
                        noise_scale=0.20, use_form=True, horizon=2,
                    )
                elif mode == "wxy_tri_mpc_h3":
                    chosen = mpc.select_action(
                        s, s_g, alpha, prev_tail=prev_tail, exec_steps=exec_steps,
                        noise_scale=0.20, use_form=True, horizon=3,
                    )
                else:
                    raise ValueError(mode)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                chosen_seq = chosen.view(chunk, ACT_DIM)
                prev_tail = chosen_seq[exec_steps:].clone() if exec_steps < chunk else None
                chunk_actions = sampler.unnorm_action(chosen_seq.numpy())

                done = False
                for k_step in range(exec_steps):
                    if step_i >= max_steps:
                        break
                    prev_pos = sampler.norm_state(obs["agent_pos"])
                    act_to_run = chunk_actions[k_step]
                    if ood_mode == "action_drop" and ep_rng.random() < 0.20:
                        # 20% 概率执行器瞬时卡顿/丢包（维持上一帧控制指令）
                        act_to_run = last_exec_act
                    else:
                        last_exec_act = act_to_run.copy()
                    obs, reward, terminated, truncated, info = env.step(act_to_run)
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
            "stall_triggers": int(mpc.stall_triggers),
        }
        print(
            f"[eval:{mode:<16}|ood={ood_mode:<12}|seeds={seed_start}..{seed_start+n_episodes-1}] "
            f"Succ={out[mode]['success_rate']:.3f} | Lift={out[mode]['lift_rate']:.3f} | "
            f"MaxR={out[mode]['mean_max_reward']:.2f}±{out[mode]['std_max_reward']:.2f} | "
            f"P50={p50:.2f}ms ({out[mode]['hz']:.0f}Hz) | stalls={mpc.stall_triggers}",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to saved aloha_v6_pretrained_s*.pt")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--chunk", type=int, default=48)
    ap.add_argument("--exec_steps", type=int, default=24)
    ap.add_argument("--eval_eps", type=int, default=50)
    ap.add_argument("--seed_start", type=int, default=1000)
    ap.add_argument("--also_holdout", action="store_true", help="同时在全新未见过 seeds 2000..2049 上复测")
    ap.add_argument("--ood_suite", action="store_true", help="运行三大 OOD 扰动套件（occlusion/action_drop/sensor_noise）与 AUROC")
    ap.add_argument("--save_v7_ckpt", default="")
    ap.add_argument("--load_v7_ckpt", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/bench_gym_aloha_v7_tri_mpc_s0.json")
    args = ap.parse_args()

    t_load = time.perf_counter()
    data = load_lerobot_aloha_hi()
    sampler = AlohaPretrainedSampler(data, chunk=args.chunk, exec_steps=args.exec_steps, color_jitter=False)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    m, fusion, flow_head = _build_models(args.chunk, 192, 3, torch.device("cpu"), arch="resnet18", pretrained=False)
    m.load_state_dict(ckpt["m"], strict=False)
    fusion.load_state_dict(ckpt["fusion"])
    flow_head.load_state_dict(ckpt["flow"])
    print(f"[load] {args.ckpt} + data in {time.perf_counter()-t_load:.1f}s", flush=True)

    a_dim = args.chunk * ACT_DIM
    if args.load_v7_ckpt:
        v7 = torch.load(args.load_v7_ckpt, map_location="cpu", weights_only=False)
        form = ContinuousFormLayer(z_dim=192, a_dim=a_dim, zd=16, levels=16, n_phases=5, hidden=256)
        tpred = CausalTemporalPredictor(z_dim=192, a_dim=a_dim, d_model=192, n_heads=4, n_layers=2, max_ctx=6)
        form.load_state_dict(v7["form"])
        tpred.load_state_dict(v7["tpred"])
        form.eval()
        tpred.eval()
        train_info = v7.get("train_info", {})
        ph_counts = v7.get("phase_counts", [])
        print(f"[load_v7_ckpt] {args.load_v7_ckpt}", flush=True)
    else:
        t_enc = time.perf_counter()
        cache = precompute_latent_trajectories(m, fusion, sampler, torch.device(args.device))
        ph_counts = np.bincount(cache["phases"], minlength=5).tolist()
        print(
            f"[precompute] 20,000 latents in {time.perf_counter()-t_enc:.1f}s | phase_counts={ph_counts}",
            flush=True,
        )

        form, tpred, train_info = train_form_and_temporal(
            cache["latents"],
            cache["phases"],
            sampler,
            device=torch.device(args.device),
            exec_steps=args.exec_steps,
            steps=args.steps,
            bs=args.bs,
            lr=args.lr,
            seed=args.seed,
        )
        print(f"[form+temporal] {train_info}", flush=True)
        if args.save_v7_ckpt:
            os.makedirs(os.path.dirname(args.save_v7_ckpt) or ".", exist_ok=True)
            torch.save(
                {"form": form.state_dict(), "tpred": tpred.state_dict(), "train_info": train_info, "phase_counts": ph_counts},
                args.save_v7_ckpt,
            )
            print(f"[save_v7_ckpt] {args.save_v7_ckpt}", flush=True)

    payload = {
        "benchmark": "gym_aloha/AlohaTransferCube-v0 [v7: 3D ContinuousFormLayer + CausalTemporalPredictor Multi-Step MPC]",
        "args": vars(args),
        "phase_counts": ph_counts,
        "form_temporal_train": train_info,
        "form_temporal_params_m": round(
            (sum(p.numel() for p in form.parameters()) + sum(p.numel() for p in tpred.parameters())) / 1e6, 3
        ),
    }

    if args.ood_suite:
        ood_modes = ["flow_e24", "wxy_1step", "wxy_form_1step", "wxy_tri_mpc_h3"]
        ood_res = {}
        ood_auroc = {}
        for om in ("occlusion", "action_drop", "sensor_noise"):
            if om != "action_drop":
                ood_auroc[om] = eval_ood_detection_auroc(m, fusion, flow_head, form, sampler, ood_mode=om)
                print(f"[ood-auroc:{om:<12}] {ood_auroc[om]}", flush=True)
            ood_res[om] = eval_tri_mpc(
                m, fusion, flow_head, form, tpred, sampler,
                modes=ood_modes, chunk=args.chunk, exec_steps=args.exec_steps,
                n_episodes=args.eval_eps, seed_start=args.seed_start, ood_mode=om,
            )
        payload["ood_detection_auroc"] = ood_auroc
        payload["ood_results"] = ood_res
    else:
        modes = ["flow_e24", "wxy_1step", "wxy_form_1step", "wxy_tri_mpc_h2", "wxy_tri_mpc_h3"]
        payload["results"] = eval_tri_mpc(
            m, fusion, flow_head, form, tpred, sampler,
            modes=modes, chunk=args.chunk, exec_steps=args.exec_steps,
            n_episodes=args.eval_eps, seed_start=args.seed_start,
        )
        if args.also_holdout:
            payload["results_holdout_2000"] = eval_tri_mpc(
                m, fusion, flow_head, form, tpred, sampler,
                modes=modes, chunk=args.chunk, exec_steps=args.exec_steps,
                n_episodes=args.eval_eps, seed_start=2000,
            )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
