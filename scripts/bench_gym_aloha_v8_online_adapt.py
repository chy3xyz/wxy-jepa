"""ALOHA v8 在线自监督世界模型微调（Online Continual Adaptation）验证脚本。

核心原则（零专家标签、零外部奖励、零视觉表征坍缩）：
1. 严格冻结视觉编码器 enc、本体融合层 fusion 与流匹配策略头 flow_head，保证策略流形与 Clean 域能力 100% 锁定；
2. 持续在线更新物层多预测器集成 (m.pred + m.pred_ens) 与悲观价值头 (m.value_head)：
   - 部署期每局收集无标注交互转移 (o_t, pos_t, a_t, o_{t+exec}, pos_{t+exec})；
   - 回合结束仅基于双臂本体关节序列 (14D) 用 extract_aloha_contact_phases 自动估计纯自监督物理接触阶段进度
     （0=Approach -> 1=Grasp -> 2=Lift -> 3=Transfer -> 4=Done），全程零环境奖励、零人工标注；
   - 回合间隙以 50% 在线无标注缓冲 + 50% 离线示教回放 + L2 锚定正则 + 前/后验证 MSE 安全门控，快速微调
     物层预测器集成与悲观价值头（MPS 约 1-2s/轮）；
3. 支持对比两种模式：
   - world_only：纯世界模型在线微调（仅更新物层预测器集成与悲观价值头）；
   - world_plus_stat：在 world_only 基础上叠加零梯度 6 参数 OnlineInputStatAligner（滑动 RGB 通道均值/方差光照对齐）。
"""

import argparse
import copy
import json
import os
import time
from typing import Dict, List, Optional

import gymnasium as gym
import gym_aloha  # noqa: F401
import numpy as np
import torch

from scripts.bench_gym_aloha_v6_pretrained import (
    ACT_DIM,
    AlohaPretrainedSampler,
    _build_models,
    _preprocess_hi,
    load_lerobot_aloha_hi,
)
from wxyjepa import (
    OnlineInputStatAligner,
    OnlineWorldModelAdapter,
    extract_aloha_contact_phases,
    filter_in_manifold,
)


def apply_domain_shift(img_u8: np.ndarray, domain: str, rng: np.random.Generator) -> np.ndarray:
    """对 160x216 RGB 图像施加可复现的真实部署域偏移（新光照 / 新物体颜色）。"""
    if domain == "clean":
        return img_u8
    img = img_u8.astype(np.float32) / 255.0
    if domain == "new_lighting":
        # 模拟傍晚暗暖室内灯光 + 色温偏移 + 轻度传感器噪点
        gain = np.array([0.74, 0.64, 0.50], dtype=np.float32).reshape(1, 1, 3)
        bias = np.array([-0.03, -0.02, 0.02], dtype=np.float32).reshape(1, 1, 3)
        noise = rng.normal(0.0, 0.025, size=img.shape).astype(np.float32)
        out = np.clip(img * gain + bias + noise, 0.0, 1.0)
        return (out * 255.0).round().astype(np.uint8)
    if domain == "new_object":
        # 将桌面红方块（强红通道）平滑重着色为未见过的紫蓝色新物体，同时叠加轻微冷光色偏
        r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        cube_mask = (r > 0.45) & (r - g > 0.16) & (r - b > 0.16)
        out = img.copy()
        out[cube_mask, 0] = r[cube_mask] * 0.45 + b[cube_mask] * 0.25
        out[cube_mask, 1] = g[cube_mask] * 0.75 + 0.08
        out[cube_mask, 2] = np.clip(r[cube_mask] * 0.90, 0.0, 1.0)
        cool_gain = np.array([0.92, 0.96, 1.05], dtype=np.float32).reshape(1, 1, 3)
        out = np.clip(out * cool_gain, 0.0, 1.0)
        return (out * 255.0).round().astype(np.uint8)
    raise ValueError(f"Unknown domain: {domain}")


@torch.no_grad()
def _score_online_wxy(
    m,
    s: torch.Tensor,
    s_g: torch.Tensor,
    alpha: torch.Tensor,
    cands: torch.Tensor,
    prev_tail: Optional[torch.Tensor],
    exec_steps: int,
    chunk: int,
) -> int:
    """统一 WXY 候选打分（目标距离 + 物层集成不确定性 + 悲观价值 + 衔接平滑）。"""
    k = cands.shape[0]
    s_k = s.expand(k, -1)
    sg_k = s_g.expand(k, -1)
    ens_p = m.predict_ensemble(s_k, cands)
    s_mean = ens_p.mean(dim=0)
    u_ens = ens_p.var(dim=0, unbiased=False).mean(dim=1)
    d_g = m.meaning.dist(s_mean, sg_k, alpha.expand(k, -1))
    if m.value_head is not None:
        v_ens = torch.stack([m.value_head(ens_p[i], sg_k) for i in range(ens_p.shape[0])], dim=0)
        v_pess = v_ens.mean(dim=0) - 0.5 * v_ens.std(dim=0, unbiased=False)
    else:
        v_pess = torch.zeros_like(d_g)
    if prev_tail is not None and exec_steps < chunk:
        ov = chunk - exec_steps
        c_seq = cands.view(k, chunk, ACT_DIM)[:, :ov, :]
        c_smooth = (c_seq - prev_tail.unsqueeze(0)).pow(2).mean(dim=(1, 2))
    else:
        c_smooth = torch.zeros_like(d_g)
    score = -d_g - 0.12 * u_ens + 0.25 * v_pess - 0.08 * c_smooth
    return int(score.argmax().item())


def _compute_self_supervised_progress(
    raw_pos_chunks: List[np.ndarray],
    r_mid: float,
    l_mid: float,
) -> List[float]:
    """零外部奖励、仅从双臂本体关节序列 (N, 14) 与离线标定夹爪阈值估计自监督物理阶段进度 [0, 1]。"""
    if not raw_pos_chunks:
        return []
    pos_arr = np.stack(raw_pos_chunks, axis=0).astype(np.float32)
    n = len(pos_arr)
    g_r = pos_arr[:, 6]
    g_l = pos_arr[:, 13]
    r_closed = g_r < r_mid
    l_closed = g_l < l_mid

    # 顺序物理阶段状态机：Approach(0) -> RightGrasp(1) -> Handoff(2) -> LeftTransfer(3)
    phases = np.zeros(n, dtype=np.int64)
    seen_r = False
    seen_both = False
    for i in range(n):
        if r_closed[i] and not l_closed[i]:
            seen_r = True
            phases[i] = 1
        elif r_closed[i] and l_closed[i]:
            seen_r = True
            seen_both = True
            phases[i] = 2
        elif (not r_closed[i]) and l_closed[i] and (seen_r or seen_both):
            phases[i] = 3
        else:
            phases[i] = 3 if seen_both and i >= int(0.75 * n) else 0

    # 映射：仅接近->0.10，仅右爪抓握->0.35，双爪空中交接->0.82，完成左爪接管->1.00
    phase_map = {0: 0.10, 1: 0.35, 2: 0.82, 3: 1.00}
    out = [0.10] * n
    max_fut = 0
    for i in range(n - 1, -1, -1):
        p_i = int(phases[i])
        if p_i > max_fut:
            max_fut = p_i
        out[i] = float(0.75 * phase_map[max_fut] + 0.25 * phase_map[p_i])
    return out


@torch.no_grad()
def _run_episodes(
    m,
    fusion,
    flow_head,
    sampler: AlohaPretrainedSampler,
    *,
    domain: str,
    n_episodes: int,
    seed_start: int,
    exec_steps: int = 24,
    chunk: int = 48,
    use_guard: bool = True,
    collect_adapter: Optional[OnlineWorldModelAdapter] = None,
    stat_aligner: Optional[OnlineInputStatAligner] = None,
    update_stat: bool = False,
    grip_mids: tuple = (0.0, 0.0),
) -> Dict[str, float]:
    """在指定域上运行 n_episodes 局，可选无标注收集交互轨迹至 adapter.buffer。"""
    m_cpu = m.to("cpu").eval()
    fu_cpu = fusion.to("cpu").eval()
    f_cpu = flow_head.to("cpu").eval()
    cy, cx = sampler.cy, sampler.cx
    s_g = m_cpu.enc_t(sampler.global_goal_obs_batch).mean(dim=0, keepdim=True)

    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos")
    succs, lifts, maxrs, pred_errs, ens_errs = [], [], [], [], []

    for ep in range(n_episodes):
        ep_rng = np.random.default_rng(seed_start + ep + 99991)
        obs, info = env.reset(seed=seed_start + ep)
        prev_pos = sampler.norm_state(obs["agent_pos"])
        prev_tail = None
        ep_max_r, ep_succ, step_i = 0.0, False, 0

        # 暂存本局无标注转移，回合结束仅用本体序列算自监督进度（绝不读 reward/is_success）
        ep_transitions = []
        ep_raw_pos = []

        while step_i < 400:
            raw_img = apply_domain_shift(_preprocess_hi(obs["pixels"]["top"], cy, cx), domain, ep_rng)
            if stat_aligner is not None:
                if update_stat:
                    stat_aligner.observe(raw_img)
                cur_img = stat_aligner.transform(raw_img)
            else:
                cur_img = raw_img

            cur_raw_pos = np.asarray(obs["agent_pos"], dtype=np.float32).copy()
            cur_pos = sampler.norm_state(cur_raw_pos)
            pos_vec = np.concatenate([prev_pos, cur_pos], axis=-1).astype(np.float32)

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

            ens_pred = m_cpu.predict_ensemble(s, chosen.unsqueeze(0))
            s_pred = ens_pred[0]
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

            nxt_raw = apply_domain_shift(_preprocess_hi(obs["pixels"]["top"], cy, cx), domain, ep_rng)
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
            ens_errs.append(float((ens_pred - s_nxt_t.unsqueeze(0)).pow(2).mean().item()))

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
    return {
        "success_rate": round(float(np.mean(succs)), 4),
        "lift_rate": round(float(np.mean(lifts)), 4),
        "mean_max_reward": round(float(np.mean(maxrs)), 4),
        "online_pred_mse": round(float(np.mean(pred_errs)), 5),
        "online_ens_mse": round(float(np.mean(ens_errs)), 5),
    }


def run_online_adaptation_experiment(
    base_m,
    base_fusion,
    base_flow,
    sampler: AlohaPretrainedSampler,
    ref_aligner: Optional[OnlineInputStatAligner],
    grip_mids: tuple,
    *,
    domain: str,
    mode: str,
    device: torch.device,
    rounds: int = 3,
    collect_eps_per_round: int = 20,
    eval_eps: int = 30,
    adapt_steps_per_round: int = 80,
    seed: int = 0,
) -> Dict:
    m = copy.deepcopy(base_m)
    fusion = copy.deepcopy(base_fusion)
    flow_head = copy.deepcopy(base_flow)
    stat_aligner = copy.deepcopy(ref_aligner) if (mode == "world_plus_stat" and ref_aligner is not None) else None

    adapter = OnlineWorldModelAdapter(
        m,
        fusion,
        lr_world=2.5e-4,
        anchor_weight=3e-3,
        adapt_visual_head=False,
        capacity=2000,
    )
    s_goal = m.enc_t(sampler.global_goal_obs_batch).mean(dim=0, keepdim=True)

    def _offline_sampler(bs: int, rng: np.random.Generator, dev: torch.device) -> Dict[str, torch.Tensor]:
        b = sampler.batch(bs, rng, dev)
        return dict(o=b["o"], pos=b["pos"], a=b["a"], o2=b["o2"], pos2=b["pos2"])

    history: List[Dict] = []

    # Round 0: Zero-Shot 冻结基线（新域 + Clean 防遗忘锚点）
    r0_guard = _run_episodes(m, fusion, flow_head, sampler, domain=domain, n_episodes=eval_eps, seed_start=2000, use_guard=True)
    r0_direct = _run_episodes(m, fusion, flow_head, sampler, domain=domain, n_episodes=eval_eps, seed_start=2000, use_guard=False)
    r0_clean = _run_episodes(m, fusion, flow_head, sampler, domain="clean", n_episodes=20, seed_start=1000, use_guard=True)
    print(
        f"[{domain}|{mode}|Round 0 Zero-Shot] wxy_guard: Succ={r0_guard['success_rate']:.3f} Lift={r0_guard['lift_rate']:.3f} "
        f"MaxR={r0_guard['mean_max_reward']:.2f} predMSE={r0_guard['online_pred_mse']:.4f} ensMSE={r0_guard['online_ens_mse']:.4f} | "
        f"flow_direct: Succ={r0_direct['success_rate']:.3f} | clean_anchor: Succ={r0_clean['success_rate']:.3f}",
        flush=True,
    )
    history.append({"round": 0, "wxy_guard": r0_guard, "flow_direct": r0_direct, "clean_anchor": r0_clean, "adapt_stats": None})

    for rd in range(1, rounds + 1):
        # 1) 部署采集无标注交互轨迹（互不重叠种子 3000+）
        t_col = time.perf_counter()
        deploy_stats = _run_episodes(
            m, fusion, flow_head, sampler,
            domain=domain, n_episodes=collect_eps_per_round,
            seed_start=3000 + (rd - 1) * 100, use_guard=True,
            collect_adapter=adapter, stat_aligner=stat_aligner, update_stat=True,
            grip_mids=grip_mids,
        )
        # 2) 回合间隙纯自监督在线微调（仅更新物层预测器集成 + 悲观价值头）
        t_ad = time.perf_counter()
        adapt_stats = adapter.adapt(
            device=device,
            s_goal=s_goal,
            steps=adapt_steps_per_round,
            bs=32,
            offline_sampler=_offline_sampler,
            offline_ratio=0.5,
            seed=seed + rd * 17,
            safety_gate=True,
        )
        adapt_s = round(time.perf_counter() - t_ad, 2)
        adapt_stats["adapt_wall_s"] = adapt_s
        adapt_stats["collect_wall_s"] = round(t_ad - t_col, 1)

        # 3) 固定未见过评测集（2000..）+ Clean 防遗忘锚点（1000..1019，Clean 评测不带偏移统计）
        ev_guard = _run_episodes(
            m, fusion, flow_head, sampler,
            domain=domain, n_episodes=eval_eps, seed_start=2000, use_guard=True,
            stat_aligner=stat_aligner, update_stat=False,
        )
        ev_direct = (
            r0_direct
            if mode == "world_only"
            else _run_episodes(
                m, fusion, flow_head, sampler,
                domain=domain, n_episodes=eval_eps, seed_start=2000, use_guard=False,
                stat_aligner=stat_aligner, update_stat=False,
            )
        )
        ev_clean = _run_episodes(
            m, fusion, flow_head, sampler,
            domain="clean", n_episodes=20, seed_start=1000, use_guard=True,
            stat_aligner=None, update_stat=False,
        )
        print(
            f"[{domain}|{mode}|Round {rd} Adapted ({adapt_s}s, buf={int(adapt_stats['buffer_size'])})] "
            f"wxy_guard: Succ={ev_guard['success_rate']:.3f} Lift={ev_guard['lift_rate']:.3f} "
            f"MaxR={ev_guard['mean_max_reward']:.2f} predMSE={ev_guard['online_pred_mse']:.4f} ensMSE={ev_guard['online_ens_mse']:.4f} | "
            f"flow_direct: Succ={ev_direct['success_rate']:.3f} | clean_anchor: Succ={ev_clean['success_rate']:.3f} "
            f"| rb={int(adapt_stats['rolled_back'])}",
            flush=True,
        )
        history.append(
            {
                "round": rd,
                "deploy_collect": deploy_stats,
                "adapt_stats": adapt_stats,
                "wxy_guard": ev_guard,
                "flow_direct": ev_direct,
                "clean_anchor": ev_clean,
            }
        )

    return {"domain": domain, "mode": mode, "history": history, "total_rollbacks": adapter.rollbacks}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/tmp/wxy_aloha_data/aloha_v6_pretrained_s0.pt")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--domains", nargs="+", default=["new_lighting", "new_object"])
    ap.add_argument("--modes", nargs="+", default=["world_only", "world_plus_stat"])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--collect_eps", type=int, default=20)
    ap.add_argument("--eval_eps", type=int, default=30)
    ap.add_argument("--adapt_steps", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/bench_gym_aloha_v8_online_adapt_s0.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    data = load_lerobot_aloha_hi()
    sampler = AlohaPretrainedSampler(data, chunk=48, exec_steps=24, color_jitter=False)
    # 用离线训练集抽样 200 帧标定零梯度通道参考统计
    cy, cx = sampler.cy, sampler.cx
    ref_crops = data["frames"][:: max(1, len(data["frames"]) // 200), cy : cy + 160, cx : cx + 216]
    ref_aligner = OnlineInputStatAligner.from_images(ref_crops, momentum=0.02, strength=0.80, deadzone=0.02)
    r_mid = 0.5 * (float(data["states"][:, 6].min()) + float(data["states"][:, 6].max()))
    l_mid = 0.5 * (float(data["states"][:, 13].min()) + float(data["states"][:, 13].max()))
    grip_mids = (r_mid, l_mid)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    base_m, base_fusion, base_flow = _build_models(48, 192, 3, torch.device("cpu"), arch="resnet18", pretrained=False)
    base_m.load_state_dict(ckpt["m"], strict=False)
    base_fusion.load_state_dict(ckpt["fusion"])
    base_flow.load_state_dict(ckpt["flow"])
    print(f"[load] {args.ckpt} in {time.perf_counter()-t0:.1f}s", flush=True)

    results = {}
    for dom in args.domains:
        results[dom] = {}
        for mode in args.modes:
            results[dom][mode] = run_online_adaptation_experiment(
                base_m,
                base_fusion,
                base_flow,
                sampler,
                ref_aligner,
                grip_mids,
                domain=dom,
                mode=mode,
                device=torch.device(args.device),
                rounds=args.rounds,
                collect_eps_per_round=args.collect_eps,
                eval_eps=args.eval_eps,
                adapt_steps_per_round=args.adapt_steps,
                seed=args.seed,
            )

    payload = {
        "benchmark": "gym_aloha/AlohaTransferCube-v0 [v8: Online Self-Supervised World-Model Adaptation]",
        "args": vars(args),
        "results": results,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
