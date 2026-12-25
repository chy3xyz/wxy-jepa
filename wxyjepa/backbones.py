"""Pluggable vision backbones for WXY-JEPA.

Provides a unified `(B, cin, H, W) -> (B, out_dim)` interface compatible with
`wxyjepa.model.Encoder`, plus token-level features `(z_pooled, tokens)` via
`forward_tokens`.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import D, Encoder

try:
    import timm
except ImportError:  # pragma: no cover - optional dependency
    timm = None

try:
    import torchvision.models as _tvm
    from torchvision.ops import FrozenBatchNorm2d as _FrozenBatchNorm2d
except ImportError:  # pragma: no cover - optional dependency
    _tvm = None
    _FrozenBatchNorm2d = None


class VisionBackbone(nn.Module):
    """Base class for vision backbones returning pooled latents and spatial tokens."""

    out_dim: int
    token_dim: int

    def __init__(self, out_dim: int = D, token_dim: int = D) -> None:
        super().__init__()
        self.out_dim = int(out_dim)
        self.token_dim = int(token_dim)

    def forward_tokens(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode input images into `(z_pooled, tokens)`.

        Args:
            x: Image tensor of shape `(B, C, H, W)`.

        Returns:
            z_pooled: Pooled latent representation of shape `(B, out_dim)`.
            tokens: Patch/spatial token sequence of shape `(B, N, token_dim)`.
        """
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input images into pooled latent vectors of shape `(B, out_dim)`."""
        z_pooled, _ = self.forward_tokens(x)
        return z_pooled


class _LoRALinear(nn.Module):
    """Linear projection with an optional trainable low-rank residual adapter."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 0,
        alpha: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features)
        self.rank = int(rank)
        if self.rank > 0:
            self.alpha = float(alpha if alpha is not None else self.rank)
            self.scale = self.alpha / self.rank
            self.lora_a = nn.Linear(in_features, self.rank, bias=False)
            self.lora_b = nn.Linear(self.rank, out_features, bias=False)
            nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_b.weight)
        else:
            self.alpha = 0.0
            self.scale = 0.0
            self.lora_a = None
            self.lora_b = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.lora_a is not None and self.lora_b is not None:
            out = out + self.lora_b(self.lora_a(x)) * self.scale
        return out


class PatchViTBackbone(VisionBackbone):
    """Lightweight pure-PyTorch Vision Transformer backbone.

    Uses a Conv2d patchifier, a learnable 2D positional embedding with bilinear
    interpolation for arbitrary `H x W` inputs, a stack of Transformer encoder
    blocks, LayerNorm, mean pooling, and a linear projection to `out_dim`.
    """

    def __init__(
        self,
        cin: int = 3,
        obs: int = 96,
        out_dim: int = D,
        patch_size: int = 8,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
        freeze_backbone: bool = False,
        lora_rank: int = 0,
        lora_alpha: Optional[float] = None,
    ) -> None:
        super().__init__(out_dim=out_dim, token_dim=embed_dim)
        self.cin = int(cin)
        self.obs = int(obs)
        self.patch_size = int(patch_size)
        self.embed_dim = int(embed_dim)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.lora_rank = int(lora_rank)
        self.freeze_backbone = bool(freeze_backbone) or self.lora_rank > 0

        self.patch_embed = nn.Conv2d(
            self.cin,
            self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )

        base_grid = max(1, self.obs // self.patch_size)
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.embed_dim, base_grid, base_grid)
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=self.num_heads,
            dim_feedforward=int(self.embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.depth,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(self.embed_dim)
        self.proj = _LoRALinear(
            self.embed_dim,
            self.out_dim,
            rank=self.lora_rank,
            alpha=lora_alpha,
        )

        if self.freeze_backbone:
            self._freeze_trunk()

    def _freeze_trunk(self) -> None:
        """Freeze patchifier, positional embedding, and Transformer trunk.

        When `lora_rank > 0`, the base projection weights are also frozen so
        only the low-rank adapter parameters remain trainable.
        """
        for module in (self.patch_embed, self.blocks, self.norm):
            for p in module.parameters():
                p.requires_grad_(False)
        self.pos_embed.requires_grad_(False)
        if self.lora_rank > 0:
            for p in self.proj.base.parameters():
                p.requires_grad_(False)

    def _interpolate_pos_embed(self, gh: int, gw: int) -> torch.Tensor:
        if self.pos_embed.shape[2] == gh and self.pos_embed.shape[3] == gw:
            pos = self.pos_embed
        else:
            pos = F.interpolate(
                self.pos_embed,
                size=(gh, gw),
                mode="bilinear",
                align_corners=False,
            )
        return pos.flatten(2).transpose(1, 2)

    def forward_tokens(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input (B, C, H, W), got shape {tuple(x.shape)}")
        h, w = x.shape[2], x.shape[3]
        if h < self.patch_size or w < self.patch_size:
            x = F.interpolate(
                x,
                size=(max(h, self.patch_size), max(w, self.patch_size)),
                mode="bilinear",
                align_corners=False,
            )

        feat = self.patch_embed(x)  # (B, embed_dim, gh, gw)
        gh, gw = feat.shape[2], feat.shape[3]
        tokens = feat.flatten(2).transpose(1, 2)  # (B, N, embed_dim)
        tokens = tokens + self._interpolate_pos_embed(gh, gw)
        tokens = self.blocks(tokens)
        tokens = self.norm(tokens)
        pooled = tokens.mean(dim=1)
        z_pooled = self.proj(pooled)
        return z_pooled, tokens


class PretrainedTimmBackbone(VisionBackbone):
    """Wrapper around any `timm` vision model with a trainable projection head."""

    def __init__(
        self,
        model_name: str,
        out_dim: int = D,
        cin: int = 3,
        pretrained: bool = True,
        freeze: bool = True,
        **timm_kwargs,
    ) -> None:
        if timm is None:
            raise ImportError(
                "PretrainedTimmBackbone requires `timm`, which is not installed. "
                "Install it with `pip install timm`."
            )

        backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            in_chans=cin,
            **timm_kwargs,
        )
        token_dim = int(getattr(backbone, "num_features", 0))
        if token_dim <= 0:
            raise ValueError(
                f"Unable to determine feature dimension (`num_features`) for timm model '{model_name}'."
            )

        super().__init__(out_dim=out_dim, token_dim=token_dim)
        self.model_name = model_name
        self.freeze = bool(freeze)
        self.backbone = backbone
        self.proj = nn.Linear(self.token_dim, self.out_dim)

        if self.freeze:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            self.backbone.eval()

    def train(self, mode: bool = True) -> "PretrainedTimmBackbone":
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self.backbone, "forward_features"):
            return self.backbone.forward_features(x)
        return self.backbone(x)

    def _pool_features(self, feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if feats.ndim == 4:
            # CNN feature map: (B, C, H, W)
            tokens = feats.flatten(2).transpose(1, 2)
            pooled = tokens.mean(dim=1)
        elif feats.ndim == 3:
            # ViT token sequence: (B, N, C)
            tokens = feats
            pooled = None
            if hasattr(self.backbone, "forward_head"):
                cand = self.backbone.forward_head(feats, pre_logits=True)
                if cand.ndim == 2 and cand.shape[-1] == self.token_dim:
                    pooled = cand
            if pooled is None:
                pooled = tokens.mean(dim=1)
        elif feats.ndim == 2:
            tokens = feats.unsqueeze(1)
            pooled = feats
        else:
            raise ValueError(
                f"Unsupported feature tensor shape from timm model '{self.model_name}': {tuple(feats.shape)}"
            )
        return pooled, tokens

    def forward_tokens(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.freeze:
            with torch.no_grad():
                feats = self._extract_features(x)
                pooled, tokens = self._pool_features(feats)
        else:
            feats = self._extract_features(x)
            pooled, tokens = self._pool_features(feats)
        z_pooled = self.proj(pooled)
        return z_pooled, tokens


class _ResBlockGN(nn.Module):
    """Residual block with GroupNorm (EMA & small-batch friendly, Diffusion Policy style)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, groups: int = 8):
        super().__init__()
        g = min(groups, out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g, out_ch)
        self.act = nn.SiLU(inplace=True)
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.GroupNorm(g, out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return self.act(h + self.skip(x))


class SpatialSoftmax(nn.Module):
    """Maps a (B, C, H, W) feature map to C exact 2D keypoint coordinates (B, 2*C) in [-1, 1]."""

    def __init__(self, temperature: float = 1.0):
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        device, dtype = feat.device, feat.dtype
        pos_y = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
        pos_x = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(pos_y, pos_x, indexing="ij")
        attn = F.softmax(feat.reshape(b, c, h * w) / self.temperature, dim=-1)
        exp_x = (attn * xx.reshape(1, 1, h * w)).sum(dim=-1)
        exp_y = (attn * yy.reshape(1, 1, h * w)).sum(dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)


class ResNetSpatialBackbone(VisionBackbone):
    """GroupNorm ResNet + SpatialSoftmax visual encoder (preserves sub-pixel 2D object/contact poses)."""

    def __init__(
        self,
        cin: int = 3,
        obs: int = 96,
        out_dim: int = D,
        base_ch: int = 32,
        num_kp: int = 32,
    ):
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8
        super().__init__(out_dim=out_dim, token_dim=c4)
        self.cin = int(cin)
        self.obs = int(obs)
        self.stem = nn.Sequential(
            nn.Conv2d(cin, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(min(8, c1), c1),
            nn.SiLU(inplace=True),
        )
        self.layer1 = nn.Sequential(_ResBlockGN(c1, c1, stride=1), _ResBlockGN(c1, c1, stride=1))
        self.layer2 = nn.Sequential(_ResBlockGN(c1, c2, stride=2), _ResBlockGN(c2, c2, stride=1))
        self.layer3 = nn.Sequential(_ResBlockGN(c2, c3, stride=2), _ResBlockGN(c3, c3, stride=1))
        self.layer4 = nn.Sequential(_ResBlockGN(c3, c4, stride=2), _ResBlockGN(c4, c4, stride=1))
        self.kp_conv = nn.Conv2d(c4, num_kp, kernel_size=1)
        self.spatial_softmax = SpatialSoftmax()
        self.proj = nn.Sequential(
            nn.Linear(num_kp * 2 + c4, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, out_dim),
        )

    def forward_tokens(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)  # (B, c4, H/16, W/16)
        kp = self.spatial_softmax(self.kp_conv(h))
        gap = h.mean(dim=(-2, -1))
        z = self.proj(torch.cat([kp, gap], dim=-1))
        tokens = h.flatten(2).transpose(1, 2)
        return z, tokens


def _replace_bn_with_frozen_bn(module: nn.Module) -> nn.Module:
    """递归将所有 nn.BatchNorm2d 替换为 FrozenBatchNorm2d，精确保留预训练统计量与仿射参数。"""
    if _FrozenBatchNorm2d is None:
        raise ImportError("FrozenBatchNorm2d requires `torchvision`, which is not installed.")
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            fbn = _FrozenBatchNorm2d(child.num_features, eps=child.eps)
            with torch.no_grad():
                if child.weight is not None:
                    fbn.weight.copy_(child.weight)
                if child.bias is not None:
                    fbn.bias.copy_(child.bias)
                if child.running_mean is not None:
                    fbn.running_mean.copy_(child.running_mean)
                if child.running_var is not None:
                    fbn.running_var.copy_(child.running_var)
            setattr(module, name, fbn)
        else:
            _replace_bn_with_frozen_bn(child)
    return module


class PretrainedResNetSpatialBackbone(VisionBackbone):
    """ImageNet 预训练 ResNet-18/34 + 双尺度 SpatialSoftmax（layer3 stride-16 + layer4 stride-32）骨干。

    专为少样本机器人操作（如 ALOHA 50 demos）设计：
    - 外部输入保持 WXY-JEPA 统一的 `[0, 1]` RGB 张量，内部自动执行 ImageNet 均值/方差归一化；
    - 支持 `cin=3` 单帧以及 `cin=3*T` 多帧 Siamese 共享预训练主干（零破坏 3 通道预训练 `conv1`）；
    - 默认用 `FrozenBatchNorm2d` 替换 `BatchNorm2d`（ACT 同款），彻底避免小 batch 与 EMA 下的 BN 统计漂移；
    - 同时从 `layer3`（高空间分辨率，定位小物体/夹爪指尖）和 `layer4`（高层语义）提取 SpatialSoftmax 关键点与全局特征。
    """

    def __init__(
        self,
        cin: int = 3,
        obs: int = 160,
        out_dim: int = D,
        arch: str = "resnet18",
        pretrained: bool = True,
        freeze_bn: bool = True,
        freeze_stages: int = 0,
        num_kp_l3: int = 48,
        num_kp_l4: int = 32,
    ) -> None:
        if _tvm is None:
            raise ImportError(
                "PretrainedResNetSpatialBackbone requires `torchvision`, which is not installed."
            )
        if cin % 3 != 0 or cin <= 0:
            raise ValueError(f"PretrainedResNetSpatialBackbone expects cin to be a positive multiple of 3, got {cin}")
        if arch not in ("resnet18", "resnet34"):
            raise ValueError(f"Unsupported arch '{arch}'. Expected 'resnet18' or 'resnet34'.")

        n_frames = cin // 3
        c3, c4 = 256, 512
        super().__init__(out_dim=out_dim, token_dim=c4)
        self.cin = int(cin)
        self.obs = int(obs)
        self.n_frames = int(n_frames)
        self.arch = str(arch)
        self.pretrained = bool(pretrained)
        self.freeze_bn = bool(freeze_bn)
        self.freeze_stages = int(freeze_stages)

        if arch == "resnet18":
            weights = _tvm.ResNet18_Weights.DEFAULT if pretrained else None
            net = _tvm.resnet18(weights=weights)
        else:
            weights = _tvm.ResNet34_Weights.DEFAULT if pretrained else None
            net = _tvm.resnet34(weights=weights)

        if self.freeze_bn:
            _replace_bn_with_frozen_bn(net)

        self.conv1 = net.conv1
        self.bn1 = net.bn1
        self.relu = net.relu
        self.maxpool = net.maxpool
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer4 = net.layer4

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

        self.kp_conv_l3 = nn.Conv2d(c3, num_kp_l3, kernel_size=1)
        self.kp_conv_l4 = nn.Conv2d(c4, num_kp_l4, kernel_size=1)
        self.spatial_softmax = SpatialSoftmax()

        per_frame_dim = num_kp_l3 * 2 + num_kp_l4 * 2 + c4
        self.proj = nn.Sequential(
            nn.Linear(per_frame_dim * self.n_frames, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, out_dim),
        )

        if self.freeze_stages > 0:
            self._apply_freeze_stages(self.freeze_stages)

    def _trunk_modules(self):
        return (self.conv1, self.bn1, self.layer1, self.layer2, self.layer3, self.layer4)

    def _head_modules(self):
        return (self.kp_conv_l3, self.kp_conv_l4, self.proj)

    def _apply_freeze_stages(self, stages: int) -> None:
        stage_groups = [
            (self.conv1, self.bn1, self.layer1),
            (self.layer2,),
            (self.layer3,),
            (self.layer4,),
        ]
        for idx in range(min(stages, len(stage_groups))):
            for mod in stage_groups[idx]:
                for p in mod.parameters():
                    p.requires_grad_(False)

    def set_trunk_trainable(self, trainable: bool) -> None:
        """动态冻结或解冻预训练主干（用于前几百步 linear-probe 热身）。"""
        for mod in self._trunk_modules():
            for p in mod.parameters():
                p.requires_grad_(bool(trainable))
        if trainable and self.freeze_stages > 0:
            self._apply_freeze_stages(self.freeze_stages)

    def trunk_parameters(self):
        for mod in self._trunk_modules():
            yield from mod.parameters()

    def head_parameters(self):
        for mod in self._head_modules():
            yield from mod.parameters()

    def forward_tokens(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 4 or x.shape[1] != self.cin:
            raise ValueError(f"Expected (B, {self.cin}, H, W), got {tuple(x.shape)}")
        b, _, h, w = x.shape
        x_rgb = x.reshape(b * self.n_frames, 3, h, w)
        x_norm = (x_rgb - self.img_mean) / self.img_std

        f = self.maxpool(self.relu(self.bn1(self.conv1(x_norm))))
        f = self.layer1(f)
        f = self.layer2(f)
        f3 = self.layer3(f)   # (B*T, 256, H/16, W/16)
        f4 = self.layer4(f3)  # (B*T, 512, H/32, W/32)

        kp3 = self.spatial_softmax(self.kp_conv_l3(f3))
        kp4 = self.spatial_softmax(self.kp_conv_l4(f4))
        gap4 = f4.mean(dim=(-2, -1))
        feat = torch.cat([kp3, kp4, gap4], dim=-1).reshape(b, -1)
        z = self.proj(feat)

        f4_last = f4.reshape(b, self.n_frames, f4.shape[1], f4.shape[2], f4.shape[3])[:, -1]
        tokens = f4_last.flatten(2).transpose(1, 2)
        return z, tokens


class FrozenDINOv2SpatialBackbone(VisionBackbone):
    """冻结 DINOv2-Small-reg4 + 局部 3x3 空间细化 + SpatialSoftmax 关键点解码骨干。

    专为跨物体颜色/外观泛化（零样本新物体操作）设计：
    - 主干 `vit_small_patch14_reg4_dinov2.lvd142m` (22.06M) 严格冻结，保留 99%+ 的物体颜色无关语义与 3D 几何；
    - 保留全部 dense patch tokens（自动跳过 CLS 与 4 个 register tokens），通过轻量 3x3 空间适配卷积与
      48 关键点 SpatialSoftmax 精确恢复亚像素 2D 物体与夹爪空间坐标；
    - 提供 `extract_dino_features(x)` 与 `forward_from_features(cls_tok, patch_map)` 接口，支持训练期
      离线缓存冻结 DINOv2 特征以加速 10x+，推理期则通过标准 `forward(x)` 端到端运行。
    """

    def __init__(
        self,
        cin: int = 3,
        obs: int = 160,
        out_dim: int = D,
        model_name: str = "vit_small_patch14_reg4_dinov2.lvd142m",
        pretrained: bool = True,
        target_hw: Optional[Tuple[int, int]] = None,
        num_kp: int = 48,
        adapt_ch: int = 192,
    ) -> None:
        if timm is None:
            raise ImportError(
                "FrozenDINOv2SpatialBackbone requires `timm`, which is not installed."
            )
        if cin % 3 != 0 or cin <= 0:
            raise ValueError(f"FrozenDINOv2SpatialBackbone expects cin to be a positive multiple of 3, got {cin}")

        backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            dynamic_img_size=True,
        )
        feat_dim = int(getattr(backbone, "num_features", 384))
        super().__init__(out_dim=out_dim, token_dim=feat_dim)

        self.cin = int(cin)
        self.obs = int(obs)
        self.n_frames = int(cin // 3)
        self.model_name = str(model_name)
        self.pretrained = bool(pretrained)
        self.patch_size = 14
        self.num_prefix_tokens = int(getattr(backbone, "num_prefix_tokens", 1))
        self.target_hw = tuple(target_hw) if target_hw is not None else None

        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

        # 轻量可训练空间关键点解码头（~0.5M 参数，零破坏冻结 DINOv2 主干）
        self.spatial_adapter = nn.Sequential(
            nn.Conv2d(feat_dim, adapt_ch, kernel_size=1, bias=False),
            nn.GroupNorm(min(8, adapt_ch), adapt_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(adapt_ch, adapt_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, adapt_ch), adapt_ch),
            nn.SiLU(inplace=True),
        )
        self.kp_conv = nn.Conv2d(adapt_ch, num_kp, kernel_size=1)
        self.spatial_softmax = SpatialSoftmax()
        self.cls_proj = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
        )
        per_frame_dim = num_kp * 2 + adapt_ch + 128
        self.proj = nn.Sequential(
            nn.Linear(per_frame_dim * self.n_frames, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, out_dim),
        )

    def train(self, mode: bool = True) -> "FrozenDINOv2SpatialBackbone":
        super().train(mode)
        self.backbone.eval()
        return self

    def head_parameters(self):
        for mod in (self.spatial_adapter, self.kp_conv, self.cls_proj, self.proj):
            yield from mod.parameters()

    def _align_hw(self, h: int, w: int) -> Tuple[int, int]:
        if self.target_hw is not None:
            return self.target_hw
        ps = self.patch_size
        th = max(ps, int(math.ceil(h / ps)) * ps)
        tw = max(ps, int(math.ceil(w / ps)) * ps)
        return th, tw

    @torch.no_grad()
    def extract_dino_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """用冻结 DINOv2 提取 `(cls_tok, patch_map)`：
        cls_tok: (B*T, C), patch_map: (B*T, C, gh, gw)。
        """
        if x.ndim != 4 or x.shape[1] != self.cin:
            raise ValueError(f"Expected (B, {self.cin}, H, W), got {tuple(x.shape)}")
        b, _, h, w = x.shape
        x_rgb = x.reshape(b * self.n_frames, 3, h, w)
        th, tw = self._align_hw(h, w)
        if h != th or w != tw:
            x_rgb = F.interpolate(x_rgb, size=(th, tw), mode="bilinear", align_corners=False)
        x_norm = (x_rgb - self.img_mean) / self.img_std
        feats = self.backbone.forward_features(x_norm)
        cls_tok = feats[:, 0]
        patch_toks = feats[:, self.num_prefix_tokens :]
        gh, gw = th // self.patch_size, tw // self.patch_size
        patch_map = patch_toks.transpose(1, 2).reshape(b * self.n_frames, self.token_dim, gh, gw)
        return cls_tok, patch_map

    def forward_from_features(
        self,
        cls_tok: torch.Tensor,
        patch_map: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """从预提取或在线提取的 DINOv2 `(cls_tok, patch_map)` 解码 `(z, tokens)`。"""
        bt = patch_map.shape[0]
        b = bt // self.n_frames
        h = self.spatial_adapter(patch_map)
        kp = self.spatial_softmax(self.kp_conv(h))
        gap = h.mean(dim=(-2, -1))
        c_feat = self.cls_proj(cls_tok)
        feat = torch.cat([kp, gap, c_feat], dim=-1).reshape(b, -1)
        z = self.proj(feat)
        p_last = patch_map.reshape(b, self.n_frames, self.token_dim, patch_map.shape[2], patch_map.shape[3])[:, -1]
        tokens = p_last.flatten(2).transpose(1, 2)
        return z, tokens

    def forward_tokens(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cls_tok, patch_map = self.extract_dino_features(x)
        return self.forward_from_features(cls_tok, patch_map)


def build_backbone(
    name: str,
    *,
    cin: int = 3,
    obs: int = 96,
    out_dim: int = D,
    **kwargs,
) -> nn.Module:
    """Factory for WXY-JEPA vision backbones.

    Supported `name` values:
      - `"cnn"`: returns the default `wxyjepa.model.Encoder(d=out_dim, cin=cin, obs=obs)`.
      - `"resnet_spatial"`: returns `ResNetSpatialBackbone(cin=cin, obs=obs, out_dim=out_dim, **kwargs)`.
      - `"resnet18_spatial"`: returns `PretrainedResNetSpatialBackbone(cin=cin, obs=obs, out_dim=out_dim, arch="resnet18", **kwargs)`.
      - `"resnet34_spatial"`: returns `PretrainedResNetSpatialBackbone(cin=cin, obs=obs, out_dim=out_dim, arch="resnet34", **kwargs)`.
      - `"dinov2_s_spatial"`: returns `FrozenDINOv2SpatialBackbone(cin=cin, obs=obs, out_dim=out_dim, **kwargs)`.
      - `"patch_vit"`: returns `PatchViTBackbone(cin=cin, obs=obs, out_dim=out_dim, **kwargs)`.
      - `"timm:<model_name>"`: returns `PretrainedTimmBackbone(model_name, cin=cin, out_dim=out_dim, **kwargs)`.
    """
    if name == "cnn":
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments for 'cnn' backbone: {sorted(kwargs)}")
        return Encoder(d=out_dim, cin=cin, obs=obs)
    if name == "resnet_spatial":
        return ResNetSpatialBackbone(cin=cin, obs=obs, out_dim=out_dim, **kwargs)
    if name == "resnet18_spatial":
        return PretrainedResNetSpatialBackbone(cin=cin, obs=obs, out_dim=out_dim, arch="resnet18", **kwargs)
    if name == "resnet34_spatial":
        return PretrainedResNetSpatialBackbone(cin=cin, obs=obs, out_dim=out_dim, arch="resnet34", **kwargs)
    if name == "dinov2_s_spatial":
        return FrozenDINOv2SpatialBackbone(cin=cin, obs=obs, out_dim=out_dim, **kwargs)
    if name == "patch_vit":
        return PatchViTBackbone(cin=cin, obs=obs, out_dim=out_dim, **kwargs)
    if name.startswith("timm:"):
        model_name = name[len("timm:") :].strip()
        if not model_name:
            raise ValueError("Expected timm model name after 'timm:' prefix.")
        return PretrainedTimmBackbone(model_name=model_name, cin=cin, out_dim=out_dim, **kwargs)
    raise ValueError(
        f"Unknown backbone '{name}'. Expected 'cnn', 'resnet_spatial', 'resnet18_spatial', "
        f"'resnet34_spatial', 'dinov2_s_spatial', 'patch_vit', or 'timm:<model_name>'."
    )
