"""自描述 Checkpoint Bundle（安全加载 + 持久化规范化统计 + 安全阈值）。

目录结构：
  <bundle_dir>/
    manifest.json     # bundle schema 版本、wxyjepa 版本、元数据与安全阈值
    config.json       # ModelConfig（重建 WXYJEPA 所需的全部结构参数）
    weights.pt        # state_dict（加载时严格使用 weights_only=True）
    gauge_stats.pt    # 持久化非持久统计 buffer（z_mean / z_inv_sqrt / z_gauge_inv_sqrt / f_mean / f_gauge_inv_sqrt）
"""

import json
import os
from typing import Any, Dict, Optional, Tuple

import torch

from .config import ModelConfig, PlanConfig, SafetyConfig
from .model import WXYJEPA

BUNDLE_SCHEMA_VERSION = "2.0"

_MEANING_STAT_KEYS = ("z_mean", "z_inv_sqrt", "z_gauge_inv_sqrt", "z_stats_n")
_FSQ_STAT_KEYS = ("f_mean", "f_gauge_inv_sqrt", "f_stats_n")


def extract_model_config(
    m: WXYJEPA,
    *,
    env: str = "push",
    cin: Optional[int] = None,
    obs: Optional[int] = None,
    u_max: float = 0.08,
    n_do: int = 33,
) -> ModelConfig:
    """从已有 WXYJEPA 实例自动反推 ModelConfig。"""
    if cin is None:
        cin = int(getattr(m, "cin", 2))
    if obs is None:
        obs = int(getattr(m, "obs", 96 if int(m.dec.k) == 6 else 32))
    return ModelConfig(
        env=env,
        cin=cin,
        obs=obs,
        a_dim=int(getattr(m, "a_dim", 2)),
        u_max=float(u_max),
        n_do=int(n_do),
        clip_metric=bool(m.meaning.clip),
        metric=str(getattr(m.meaning, "metric", "learned")),
        backbone=str(getattr(m, "backbone_name", "cnn")),
        with_intent=getattr(m, "intent", None) is not None,
        with_cont_act=getattr(m, "cont_act", None) is not None,
        with_roll=getattr(m, "roll", None) is not None,
        roll_k=int(m.roll.k) if getattr(m, "roll", None) is not None else 4,
        roll_chunk=int(m.policy.chunk) if getattr(m, "policy", None) is not None else 4,
        n_ens=1 + (len(m.pred_ens) if getattr(m, "pred_ens", None) is not None else 0),
        with_causal_self=getattr(m, "act_idm", None) is not None,
        with_temporal=getattr(m, "temporal_pred", None) is not None,
        with_quasimetric=getattr(m, "quasimetric", None) is not None,
        with_value_head=getattr(m, "value_head", None) is not None,
        proposal_head=str(getattr(m, "proposal_head_name", "none")),
        use_contact_cost=bool(m.use_contact_cost),
        contact_w=float(m.contact_w),
        no_priv_goal=bool(m.no_priv_goal),
        no_priv_state=bool(m.no_priv_state),
    ).validate()


def build_model_from_config(cfg: ModelConfig) -> WXYJEPA:
    """根据 ModelConfig 构建结构完全匹配的 WXYJEPA 实例。"""
    cfg.validate()
    m = WXYJEPA(
        clip_metric=cfg.clip_metric,
        cin=cfg.cin,
        obs=cfg.obs,
        a_dim=cfg.a_dim,
        with_intent=cfg.with_intent,
        with_roll=cfg.with_roll,
        roll_k=cfg.roll_k,
        roll_chunk=cfg.roll_chunk,
        metric=cfg.metric,
        n_ens=cfg.n_ens,
        with_causal_self=cfg.with_causal_self,
        with_cont_act=cfg.with_cont_act,
        backbone=cfg.backbone,
        with_temporal=cfg.with_temporal,
        with_quasimetric=cfg.with_quasimetric,
        with_value_head=cfg.with_value_head,
        proposal_head=cfg.proposal_head,
    )
    m.use_contact_cost = cfg.use_contact_cost
    m.contact_w = cfg.contact_w
    m.no_priv_goal = cfg.no_priv_goal
    m.no_priv_state = cfg.no_priv_state
    return m


def _collect_gauge_stats(m: WXYJEPA) -> Dict[str, torch.Tensor]:
    stats: Dict[str, torch.Tensor] = {}
    for k in _MEANING_STAT_KEYS:
        t = getattr(m.meaning, k, None)
        if isinstance(t, torch.Tensor):
            stats[f"meaning.{k}"] = t.detach().cpu().clone()
    for k in _FSQ_STAT_KEYS:
        t = getattr(m.fsq, k, None)
        if isinstance(t, torch.Tensor):
            stats[f"fsq.{k}"] = t.detach().cpu().clone()
    return stats


def _restore_gauge_stats(m: WXYJEPA, stats: Dict[str, torch.Tensor], device: torch.device) -> None:
    for k in _MEANING_STAT_KEYS:
        key = f"meaning.{k}"
        if key in stats and hasattr(m.meaning, k):
            getattr(m.meaning, k).copy_(stats[key].to(device))
    for k in _FSQ_STAT_KEYS:
        key = f"fsq.{k}"
        if key in stats and hasattr(m.fsq, k):
            getattr(m.fsq, k).copy_(stats[key].to(device))


def save_bundle(
    bundle_dir: str,
    model: WXYJEPA,
    model_cfg: Optional[ModelConfig] = None,
    plan_cfg: Optional[PlanConfig] = None,
    safety_cfg: Optional[SafetyConfig] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """将模型、配置、持久化规范化统计与安全配置打包为自描述目录。"""
    os.makedirs(bundle_dir, exist_ok=True)
    cfg = (model_cfg or extract_model_config(model)).validate()
    p_cfg = (plan_cfg or PlanConfig()).validate()
    if safety_cfg is not None:
        p_cfg.safety = safety_cfg.validate()

    cfg.to_json(os.path.join(bundle_dir, "config.json"))
    torch.save(
        {k: v.detach().cpu() for k, v in model.state_dict().items()},
        os.path.join(bundle_dir, "weights.pt"),
    )
    torch.save(
        _collect_gauge_stats(model),
        os.path.join(bundle_dir, "gauge_stats.pt"),
    )
    manifest = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "plan_config": p_cfg.to_dict(),
        "metadata": metadata or {},
    }
    with open(os.path.join(bundle_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return bundle_dir


def load_bundle(
    bundle_dir: str,
    device: str = "cpu",
    strict: bool = True,
) -> Tuple[WXYJEPA, ModelConfig, PlanConfig, Dict[str, Any]]:
    """安全加载自描述 Bundle（使用 weights_only=True 并恢复规范化统计）。"""
    manifest_path = os.path.join(bundle_dir, "manifest.json")
    cfg_path = os.path.join(bundle_dir, "config.json")
    weights_path = os.path.join(bundle_dir, "weights.pt")
    stats_path = os.path.join(bundle_dir, "gauge_stats.pt")

    for p in (manifest_path, cfg_path, weights_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Bundle 缺少必要文件: {p}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    schema = manifest.get("schema_version")
    if schema != BUNDLE_SCHEMA_VERSION:
        raise ValueError(f"不支持的 Bundle schema 版本: {schema!r} (期望 {BUNDLE_SCHEMA_VERSION!r})")

    cfg = ModelConfig.from_json(cfg_path)
    plan_cfg = PlanConfig.from_dict(manifest.get("plan_config", {}))
    dev = torch.device(device)

    model = build_model_from_config(cfg).to(dev)
    state = torch.load(weights_path, map_location=dev, weights_only=True)
    model.load_state_dict(state, strict=strict)

    if os.path.exists(stats_path):
        stats = torch.load(stats_path, map_location=dev, weights_only=True)
        _restore_gauge_stats(model, stats, dev)

    model.eval()
    return model, cfg, plan_cfg, manifest.get("metadata", {})
