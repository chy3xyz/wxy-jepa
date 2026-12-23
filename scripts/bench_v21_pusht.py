"""96x96 PushT 零特权 WXYTrainer 横向对比基准（v2.1 生态模块实证）。

对比三组配置（完全共享同一份 zero-leak train/val 数据划分与 30 局评测种子）：
  1. cnn_baseline : CNN + dec=0.5 + slow_feat=0.10（v2.0 基线）
  2. cnn_v21_eco  : CNN + CausalTemporal + Quasimetric + GoalValueHead + GMM + SIGReg=0.05
  3. vit_v21_eco  : PatchViT + CausalTemporal + Quasimetric + GoalValueHead + GMM + SIGReg=0.10 (dec=0.1)
"""

import argparse
import json
import os
import tempfile
import time
from typing import Dict, List

import numpy as np
import torch

from wxyjepa import (
    DomainAdapter,
    EpisodeBuffer,
    ModelConfig,
    PlanConfig,
    SafetyConfig,
    WXYAgent,
    WXYTrainer,
    benchmark_latency,
    export_program,
)


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


@torch.no_grad()
def eval_val_ranking(model: torch.nn.Module, val_buf: EpisodeBuffer, device: torch.device, seed: int = 0) -> Dict[str, float]:
    """在独立验证集上评估各度量与真实物理目标距离的 Spearman 相关性。"""
    model.eval()
    rng = np.random.default_rng(seed)
    b = val_buf.batch(256, rng, device)
    s = model.enc(b["o"])
    sg = model.enc_t(b["og"])
    true_d = torch.norm(b["s"][:, 2:4] - b["goal"], dim=-1).cpu().numpy()

    out: Dict[str, float] = {}
    gf = model.goal_feat(b["s"], b["goal"], latent=s, goal_latent=sg)
    alpha = model.meaning.alpha(s, gf)
    out["rho_wxy"] = spearman_corr(model.meaning.dist(s, sg, alpha).cpu().numpy(), true_d)
    out["rho_euc"] = spearman_corr(torch.norm(s - sg, dim=-1).cpu().numpy(), true_d)
    out["rho_euc_gauge"] = spearman_corr(model.meaning.dist_euclid_gauge(s, sg).cpu().numpy(), true_d)
    out["rho_form_gauge"] = spearman_corr(
        model.fsq.dist_form_gauge(model.fsq.quantize(s), model.fsq.quantize(sg)).cpu().numpy(),
        true_d,
    )
    if getattr(model, "quasimetric", None) is not None:
        out["rho_quasimetric"] = spearman_corr(model.quasimetric.dist(s, sg).cpu().numpy(), true_d)
    if getattr(model, "value_head", None) is not None:
        out["rho_value"] = spearman_corr(model.value_head(s, sg).cpu().numpy(), true_d)
    return out


def eval_closed_loop(
    bundle_dir: str,
    adapter: DomainAdapter,
    modes: List[str],
    n_episodes: int = 30,
    max_steps: int = 40,
    seed: int = 123,
) -> Dict[str, Dict[str, float]]:
    """在 CPU 上用 WXYAgent 跑多模式闭环评测，记录成功率、步数与单步延迟。"""
    results: Dict[str, Dict[str, float]] = {}
    for mode in modes:
        agent = WXYAgent.from_bundle(bundle_dir, device="cpu")
        agent.guard.cfg = SafetyConfig(enabled=False)
        rng = np.random.default_rng(seed)
        succ = 0
        steps_list = []
        lat_ms = []
        for _ in range(n_episodes):
            agent.reset()
            info = adapter.reset(rng)
            done = False
            st = max_steps
            for step_i in range(1, max_steps + 1):
                obs_t = info["obs"].float() if isinstance(info["obs"], torch.Tensor) else torch.from_numpy(info["obs"]).float()
                goal_obs = info["goal_obs"].float() if isinstance(info["goal_obs"], torch.Tensor) else torch.from_numpy(info["goal_obs"]).float()
                res = agent.act(obs_t, goal_obs, mode=mode)
                lat_ms.append(res.latency_ms)
                info, done = adapter.step(res.action)
                if done:
                    st = step_i
                    break
            if done:
                succ += 1
            steps_list.append(st)
        results[mode] = {
            "success": float(succ / n_episodes),
            "mean_steps": float(np.mean(steps_list)),
            "p50_ms": float(np.percentile(lat_ms, 50)) if lat_ms else 0.0,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--s1", type=int, default=800)
    parser.add_argument("--s2", type=int, default=500)
    parser.add_argument("--s3", type=int, default=350)
    parser.add_argument("--bs", type=int, default=64)
    parser.add_argument("--eval_eps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="results/bench_v21_pusht.json")
    args = parser.parse_args()

    print(f"[data] collecting {args.episodes} PushT 96x96 episodes (zero-leak 80/20 split)...", flush=True)
    t_data = time.perf_counter()
    adapter = DomainAdapter("pusht")
    full_buf = EpisodeBuffer.collect(adapter.domain, n_episodes=args.episodes, ep_len=40, seed=args.seed)
    train_buf, val_buf, _ = full_buf.split(val_ratio=0.2, test_ratio=0.0, seed=args.seed)
    print(f"[data] ready in {time.perf_counter() - t_data:.1f}s (train_n={len(train_buf.s)}, val_n={len(val_buf.s)})", flush=True)

    experiments = [
        {
            "name": "cnn_baseline",
            "cfg": ModelConfig(
                env="pusht", cin=3, obs=96, a_dim=2, u_max=adapter.u_max,
                metric="gauge", backbone="cnn", no_priv_state=True, with_causal_self=True,
            ),
            "train_kw": dict(dec_w=0.3, sigreg_w=0.0, vicreg_w=0.0, slow_feat_w=0.10),
            "modes": ["guarded_sigma", "guarded_form_gauge", "mppi"],
            "export_pt2": False,
        },
        {
            "name": "cnn_v21_eco",
            "cfg": ModelConfig(
                env="pusht", cin=3, obs=96, a_dim=2, u_max=adapter.u_max,
                metric="gauge", backbone="cnn", no_priv_state=True, with_causal_self=True,
                with_temporal=True, with_quasimetric=True, with_value_head=True, proposal_head="gmm",
            ),
            "train_kw": dict(dec_w=0.3, sigreg_w=0.05, vicreg_w=0.0, slow_feat_w=0.10),
            "modes": ["guarded_sigma", "guarded_form_gauge", "quasimetric", "proposal_guarded", "mppi", "mppi_temporal"],
            "export_pt2": False,
        },
        {
            "name": "vit_v21_eco",
            "cfg": ModelConfig(
                env="pusht", cin=3, obs=96, a_dim=2, u_max=adapter.u_max,
                metric="gauge", backbone="patch_vit", no_priv_state=True, with_causal_self=True,
                with_temporal=True, with_quasimetric=True, with_value_head=True, proposal_head="gmm",
            ),
            "train_kw": dict(dec_w=0.3, sigreg_w=0.05, vicreg_w=0.0, slow_feat_w=0.10),
            "modes": ["guarded_sigma", "guarded_form_gauge", "quasimetric", "proposal_guarded", "mppi", "mppi_temporal"],
            "export_pt2": True,
        },
    ]

    summary: Dict[str, dict] = {"args": vars(args), "groups": {}}
    for exp in experiments:
        name = exp["name"]
        print(f"\n=== [{name}] training on {args.device} (s1={args.s1}, s2={args.s2}, s3={args.s3}) ===", flush=True)
        t0 = time.perf_counter()
        trainer = WXYTrainer(exp["cfg"], device=args.device, lr=1e-3, seed=args.seed)
        hist = trainer.fit_all(
            train_buf,
            s1_steps=args.s1,
            s2_steps=args.s2,
            s3_steps=args.s3,
            bs=args.bs,
            val_buf=val_buf,
            eval_every=max(100, args.s1 // 4),
            **exp["train_kw"],
        )
        train_s = time.perf_counter() - t0
        val_loss = trainer.eval_val_loss(val_buf, bs=args.bs, dec_w=exp["train_kw"]["dec_w"])
        ranking = eval_val_ranking(trainer.model, val_buf, torch.device(args.device), seed=args.seed)

        with tempfile.TemporaryDirectory() as td:
            bdir = os.path.join(td, "bundle")
            trainer.export_bundle(bdir, plan_cfg=PlanConfig(mode="guarded_form_gauge", top_k=12, mppi_iters=3, mppi_pop=32, mppi_horizon=4))
            plan_res = eval_closed_loop(bdir, adapter, exp["modes"], n_episodes=args.eval_eps, seed=123)

            pt2_info = None
            if exp["export_pt2"]:
                pt2_path = os.path.join(td, f"{name}.pt2")
                _, max_diff = export_program(
                    trainer.model, pt2_path, obs_shape=(3, 96, 96), a_dim=2, k=16, use_quasimetric=True, device="cpu"
                )
                size_mb = os.path.getsize(pt2_path) / (1024 * 1024)
                loaded = torch.export.load(pt2_path).module()
                obs_d = torch.randn(1, 3, 96, 96)
                goal_d = torch.randn(1, 3, 96, 96)
                cand_d = torch.randn(1, 16, 2) * 0.05
                lat = benchmark_latency(lambda: loaded(obs_d, goal_d, cand_d), n_warmup=5, n_runs=30)
                pt2_info = {"size_mb": round(size_mb, 2), "max_diff": float(max_diff), **lat}

        n_params = sum(p.numel() for p in trainer.model.parameters())
        group_res = {
            "params_m": round(n_params / 1e6, 3),
            "train_s": round(train_s, 1),
            "skipped_nan": trainer.state.skipped_nan_steps,
            "val_loss": round(val_loss, 4),
            "final_losses": {k: round(v[-1], 4) if v else None for k, v in hist.items()},
            "ranking": {k: round(v, 4) for k, v in ranking.items()},
            "plan": plan_res,
            "pt2_export": pt2_info,
        }
        summary["groups"][name] = group_res
        print(f"[{name}] done in {train_s:.1f}s | params={group_res['params_m']}M | val_loss={val_loss:.4f}", flush=True)
        print(f"  ranking: {group_res['ranking']}", flush=True)
        for m_name, m_val in plan_res.items():
            print(f"  plan[{m_name:<18}]: succ={m_val['success']:.3f} steps={m_val['mean_steps']:.1f} p50={m_val['p50_ms']:.2f}ms", flush=True)
        if pt2_info:
            print(f"  pt2: {pt2_info['size_mb']}MB max_diff={pt2_info['max_diff']:.2e} P50={pt2_info['p50_ms']:.2f}ms P99={pt2_info['p99_ms']:.2f}ms ({pt2_info['hz']:.1f}Hz)", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
