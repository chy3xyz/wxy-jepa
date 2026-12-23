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
      - `"patch_vit"`: returns `PatchViTBackbone(cin=cin, obs=obs, out_dim=out_dim, **kwargs)`.
      - `"timm:<model_name>"`: returns `PretrainedTimmBackbone(model_name, cin=cin, out_dim=out_dim, **kwargs)`.
    """
    if name == "cnn":
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments for 'cnn' backbone: {sorted(kwargs)}")
        return Encoder(d=out_dim, cin=cin, obs=obs)
    if name == "resnet_spatial":
        return ResNetSpatialBackbone(cin=cin, obs=obs, out_dim=out_dim, **kwargs)
    if name == "patch_vit":
        return PatchViTBackbone(cin=cin, obs=obs, out_dim=out_dim, **kwargs)
    if name.startswith("timm:"):
        model_name = name[len("timm:") :].strip()
        if not model_name:
            raise ValueError("Expected timm model name after 'timm:' prefix.")
        return PretrainedTimmBackbone(model_name=model_name, cin=cin, out_dim=out_dim, **kwargs)
    raise ValueError(
        f"Unknown backbone '{name}'. Expected 'cnn', 'resnet_spatial', 'patch_vit', or 'timm:<model_name>'."
    )
