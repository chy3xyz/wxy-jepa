"""WXY-JEPA 强类型配置与启动前校验（零额外重依赖，支持 JSON 往返）。"""

from dataclasses import asdict, dataclass, field
import json
from typing import Any, Dict, Optional

VALID_ENVS = ("push", "pusht")
VALID_METRICS = ("learned", "white", "gauge")
VALID_DEVICES = ("cpu", "mps", "cuda")
VALID_PLAN_MODES = (
    "wxy",
    "mppi",
    "mppi_roll",
    "mppi_temporal",
    "symbolic",
    "guarded",
    "guarded_sigma",
    "guarded_form_gauge",
    "guarded_hybrid",
    "guarded_roll",
    "guarded_sigma_roll",
    "cont_direct",
    "cont_guarded",
    "cont_guarded_roll",
    "cont_sigma",
    "greedy_wxy",
    "greedy_form_gauge",
    "quasimetric",
    "proposal_guarded",
    "direct",
)
VALID_PROPOSAL_HEADS = ("none", "gmm", "flow")


@dataclass
class ModelConfig:
    """模型结构与持久化契约配置（随 Checkpoint Bundle 一起保存）。"""

    env: str = "push"
    cin: int = 2
    obs: int = 32
    a_dim: int = 2
    u_max: float = 0.08
    n_do: int = 33
    clip_metric: bool = True
    metric: str = "learned"
    backbone: str = "cnn"
    with_intent: bool = False
    with_cont_act: bool = False
    with_roll: bool = False
    roll_k: int = 4
    roll_chunk: int = 4
    n_ens: int = 1
    with_causal_self: bool = False
    with_temporal: bool = False
    with_quasimetric: bool = False
    with_value_head: bool = False
    proposal_head: str = "none"
    use_contact_cost: bool = False
    contact_w: float = 0.5
    no_priv_goal: bool = False
    no_priv_state: bool = False

    def validate(self) -> "ModelConfig":
        if self.metric not in VALID_METRICS:
            raise ValueError(f"metric 必须为 {VALID_METRICS} 之一，收到: {self.metric!r}")
        if self.proposal_head not in VALID_PROPOSAL_HEADS:
            raise ValueError(f"proposal_head 必须为 {VALID_PROPOSAL_HEADS} 之一，收到: {self.proposal_head!r}")
        if not (
            self.backbone in ("cnn", "resnet_spatial", "resnet18_spatial", "resnet34_spatial", "dinov2_s_spatial", "patch_vit")
            or self.backbone.startswith("timm:")
        ):
            raise ValueError(
                f"backbone 必须为 'cnn'/'resnet_spatial'/'resnet18_spatial'/'resnet34_spatial'/"
                f"'dinov2_s_spatial'/'patch_vit'/'timm:<name>'，收到: {self.backbone!r}"
            )
        if self.cin <= 0 or self.obs <= 0 or self.a_dim <= 0:
            raise ValueError(f"cin/obs/a_dim 必须为正整数，收到: cin={self.cin}, obs={self.obs}, a_dim={self.a_dim}")
        if self.u_max <= 0:
            raise ValueError(f"u_max 必须 > 0，收到: {self.u_max}")
        if self.n_ens < 1:
            raise ValueError(f"n_ens 必须 >= 1，收到: {self.n_ens}")
        if self.roll_k < 1 or self.roll_chunk < 1:
            raise ValueError(f"roll_k/roll_chunk 必须 >= 1，收到: k={self.roll_k}, chunk={self.roll_chunk}")
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelConfig":
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        return cls(**filtered).validate()

    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "ModelConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


@dataclass
class SafetyConfig:
    """在线安全护栏（RuntimeSafetyGuard）配置。"""

    enabled: bool = True
    abstain_threshold: Optional[float] = None
    max_u_matter: Optional[float] = None
    max_u_goal_matter: Optional[float] = None
    fallback: str = "zero"  # "zero" | "hold" | "custom"

    def validate(self) -> "SafetyConfig":
        if self.fallback not in ("zero", "hold", "custom"):
            raise ValueError(f"fallback 必须为 zero/hold/custom，收到: {self.fallback!r}")
        if self.abstain_threshold is not None and self.abstain_threshold < 0:
            raise ValueError(f"abstain_threshold 不能为负: {self.abstain_threshold}")
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SafetyConfig":
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in valid_keys}).validate()


@dataclass
class PlanConfig:
    """规划器默认配置。"""

    mode: str = "guarded_sigma"
    top_k: int = 8
    cem_horizon: int = 2
    cem_pop: int = 32
    cem_iters: int = 4
    cem_elite: int = 8
    mppi_horizon: int = 4
    mppi_pop: int = 64
    mppi_iters: int = 3
    mppi_temp: float = 0.15
    safety: SafetyConfig = field(default_factory=SafetyConfig)

    def validate(self) -> "PlanConfig":
        if self.mode not in VALID_PLAN_MODES:
            raise ValueError(f"不支持的规划模式 {self.mode!r}，可选: {VALID_PLAN_MODES}")
        if self.top_k < 1:
            raise ValueError(f"top_k 必须 >= 1，收到: {self.top_k}")
        if self.cem_elite > self.cem_pop:
            raise ValueError(f"cem_elite ({self.cem_elite}) 不能大于 cem_pop ({self.cem_pop})")
        self.safety.validate()
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PlanConfig":
        d = dict(d)
        safety_raw = d.pop("safety", None)
        safety = SafetyConfig.from_dict(safety_raw) if isinstance(safety_raw, dict) else SafetyConfig()
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()} - {"safety"}
        return cls(**{k: v for k, v in d.items() if k in valid_keys}, safety=safety).validate()


@dataclass
class TrainConfig:
    """训练流水线配置，带跨参数非法组合检查。"""

    env: str = "push"
    device: str = "cpu"
    seed: int = 0
    episodes: int = 400
    val_ratio: float = 0.0
    test_ratio: float = 0.0
    s1: int = 1200
    s2: int = 1000
    s3: int = 500
    s4: int = 150
    metric: str = "learned"
    sadl: float = 0.0
    intent_local: float = 0.0
    intent_goal: float = 0.0
    cont_act: float = 0.0
    roll_w: float = 0.0
    roll_policy_w: float = 0.0
    roll_k: int = 4
    roll_chunk: int = 4
    roll_sg: bool = False
    multistep_dg: float = 0.0
    no_priv_goal: bool = False
    no_priv_state: bool = False
    causal_self: bool = False
    s4_stable: bool = False
    ens: int = 1

    def validate(self) -> "TrainConfig":
        if self.env not in VALID_ENVS:
            raise ValueError(f"env 必须为 {VALID_ENVS} 之一，收到: {self.env!r}")
        if self.device not in VALID_DEVICES:
            raise ValueError(f"device 必须为 {VALID_DEVICES} 之一，收到: {self.device!r}")
        if self.metric not in VALID_METRICS:
            raise ValueError(f"metric 必须为 {VALID_METRICS} 之一，收到: {self.metric!r}")
        if not (0.0 <= self.val_ratio < 0.5) or not (0.0 <= self.test_ratio < 0.5):
            raise ValueError("val_ratio / test_ratio 必须在 [0.0, 0.5) 内")
        if self.val_ratio + self.test_ratio >= 0.8:
            raise ValueError("val_ratio + test_ratio 不能 >= 0.8")
        if self.multistep_dg > 0 and self.roll_w <= 0 and self.roll_policy_w <= 0:
            raise ValueError("启用 multistep_dg > 0 时必须同时启用 roll_w > 0（以构建 RolloutPredictor）")
        if self.ens < 1:
            raise ValueError(f"ens 必须 >= 1，收到: {self.ens}")
        return self

    def to_model_config(self, cin: int, obs: int, u_max: float = 0.08, n_do: int = 33) -> ModelConfig:
        self.validate()
        return ModelConfig(
            env=self.env,
            cin=cin,
            obs=obs,
            u_max=u_max,
            n_do=n_do,
            metric=self.metric,
            with_intent=bool(self.intent_local > 0 or self.intent_goal > 0),
            with_cont_act=bool(self.cont_act > 0),
            with_roll=bool(self.roll_w > 0 or self.roll_policy_w > 0),
            roll_k=self.roll_k,
            roll_chunk=self.roll_chunk,
            n_ens=self.ens,
            with_causal_self=self.causal_self,
            no_priv_goal=self.no_priv_goal,
            no_priv_state=self.no_priv_state,
        ).validate()
