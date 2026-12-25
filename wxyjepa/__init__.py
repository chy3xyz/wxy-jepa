"""WXY-JEPA: 三源合恰世界模型（物 / 象 / 义）生产级 SDK 与训练框架。"""

from .agent import RuntimeSafetyGuard, WXYAgent
from .backbones import (
    FrozenDINOv2SpatialBackbone,
    PatchViTBackbone,
    PretrainedResNetSpatialBackbone,
    PretrainedTimmBackbone,
    ResNetSpatialBackbone,
    SpatialSoftmax,
    VisionBackbone,
    build_backbone,
)
from .bundle import BUNDLE_SCHEMA_VERSION, build_model_from_config, extract_model_config, load_bundle, save_bundle
from .config import ModelConfig, PlanConfig, SafetyConfig, TrainConfig
from .data import DomainAdapter, EnvironmentAdapter, EpisodeBuffer
from .export import WXYStepModule, benchmark_latency, export_onnx, export_program, export_torchscript
from .form_3d import ContinuousFormLayer, MultiStepLatentMPC, extract_aloha_contact_phases
from .gym_adapter import GymAdapter
from .model import WXYJEPA
from .online_adapt import OnlineInputStatAligner, OnlineTransitionBuffer, OnlineWorldModelAdapter
from .planners import ActionResult, WXYPlanner
from .proposals import FlowMatchingActionHead, GMMActionHead, TemporalFlowActionHead, filter_in_manifold
from .quasimetric import GoalValueHead, QuasimetricMeaning
from .temporal import CausalTemporalPredictor, sigreg_isotropic_loss, vicreg_loss
from .trainer import TrainCheckpoint, WXYTrainer

__version__ = "2.1.0"

__all__ = [
    "__version__",
    "BUNDLE_SCHEMA_VERSION",
    "WXYJEPA",
    "WXYAgent",
    "WXYPlanner",
    "WXYTrainer",
    "WXYStepModule",
    "TrainCheckpoint",
    "ActionResult",
    "RuntimeSafetyGuard",
    "ModelConfig",
    "TrainConfig",
    "PlanConfig",
    "SafetyConfig",
    "EnvironmentAdapter",
    "DomainAdapter",
    "GymAdapter",
    "EpisodeBuffer",
    "save_bundle",
    "load_bundle",
    "extract_model_config",
    "build_model_from_config",
    "export_program",
    "export_torchscript",
    "export_onnx",
    "benchmark_latency",
    "VisionBackbone",
    "SpatialSoftmax",
    "ResNetSpatialBackbone",
    "PretrainedResNetSpatialBackbone",
    "FrozenDINOv2SpatialBackbone",
    "PatchViTBackbone",
    "PretrainedTimmBackbone",
    "build_backbone",
    "CausalTemporalPredictor",
    "vicreg_loss",
    "sigreg_isotropic_loss",
    "QuasimetricMeaning",
    "GoalValueHead",
    "FlowMatchingActionHead",
    "GMMActionHead",
    "TemporalFlowActionHead",
    "filter_in_manifold",
    "ContinuousFormLayer",
    "MultiStepLatentMPC",
    "extract_aloha_contact_phases",
    "OnlineInputStatAligner",
    "OnlineTransitionBuffer",
    "OnlineWorldModelAdapter",
]
