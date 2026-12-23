"""Multi-frame causal temporal dynamics and anti-collapse regularizers (VICReg / SIGReg)."""

from typing import Dict, Tuple

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F


def _off_diagonal(mat: Tensor) -> Tensor:
    """Return a copy of square matrix `mat` with its diagonal zeroed out."""
    d = mat.shape[0]
    if d <= 1:
        return mat.new_zeros(mat.shape)
    eye = torch.eye(d, dtype=torch.bool, device=mat.device)
    return mat.masked_fill(eye, 0.0)


class CausalTemporalPredictor(nn.Module):
    """Causal Transformer predictor over multi-frame `(s_t, a_t)` state-action histories."""

    def __init__(
        self,
        z_dim: int = 64,
        a_dim: int = 2,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        max_ctx: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if max_ctx < 1:
            raise ValueError(f"max_ctx must be >= 1, got {max_ctx}")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")

        self.z_dim = int(z_dim)
        self.a_dim = int(a_dim)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.max_ctx = int(max_ctx)

        self.in_proj = nn.Sequential(
            nn.Linear(self.z_dim + self.a_dim, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.pos_emb = nn.Parameter(torch.empty(1, self.max_ctx, self.d_model))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=self.d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.n_layers,
            norm=nn.LayerNorm(self.d_model),
            enable_nested_tensor=False,
        )
        self.head = nn.Linear(self.d_model, self.z_dim)

        # Explicit upper-triangular -inf causal mask for broad CPU/MPS/CUDA compatibility.
        causal_mask = torch.triu(
            torch.full((self.max_ctx, self.max_ctx), float("-inf")),
            diagonal=1,
        )
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(self, s_hist: Tensor, a_hist: Tensor) -> Tensor:
        """Predict next latent state from causal history `(s_hist, a_hist)`.

        Args:
            s_hist: Latent state history of shape `(B, T, z_dim)` with `1 <= T <= max_ctx`.
            a_hist: Action history of shape `(B, T, a_dim)` aligned with `s_hist`.

        Returns:
            Residual next-state prediction `s_hist[:, -1] + delta` of shape `(B, z_dim)`.
        """
        if s_hist.ndim != 3 or a_hist.ndim != 3:
            raise ValueError(
                f"Expected 3D tensors (B, T, D), got s_hist={tuple(s_hist.shape)}, "
                f"a_hist={tuple(a_hist.shape)}"
            )
        if s_hist.shape[:2] != a_hist.shape[:2]:
            raise ValueError(
                f"Batch/time mismatch: s_hist={tuple(s_hist.shape)}, a_hist={tuple(a_hist.shape)}"
            )
        if s_hist.shape[-1] != self.z_dim or a_hist.shape[-1] != self.a_dim:
            raise ValueError(
                f"Feature dim mismatch: expected z_dim={self.z_dim}, a_dim={self.a_dim}, "
                f"got {s_hist.shape[-1]}, {a_hist.shape[-1]}"
            )

        t_len = s_hist.shape[1]
        if t_len < 1 or t_len > self.max_ctx:
            raise ValueError(f"Sequence length T={t_len} must satisfy 1 <= T <= {self.max_ctx}")

        tokens = torch.cat([s_hist, a_hist], dim=-1)
        x = self.in_proj(tokens) + self.pos_emb[:, :t_len, :]
        mask = self.causal_mask[:t_len, :t_len].to(dtype=x.dtype, device=x.device)
        h = self.encoder(x, mask=mask)
        delta = self.head(h[:, -1, :])
        return s_hist[:, -1, :] + delta

    def rollout(self, s_hist: Tensor, a_seq: Tensor) -> Tensor:
        """Autoregressively roll out `H` future states with a sliding window `<= max_ctx`.

        Args:
            s_hist: Initial state history of shape `(B, T_ctx, z_dim)`.
            a_seq: Future action sequence of shape `(B, H, a_dim)`.

        Returns:
            Predicted trajectory of shape `(B, H, z_dim)`.
        """
        if s_hist.ndim != 3 or a_seq.ndim != 3:
            raise ValueError(
                f"Expected 3D tensors, got s_hist={tuple(s_hist.shape)}, a_seq={tuple(a_seq.shape)}"
            )
        if s_hist.shape[0] != a_seq.shape[0]:
            raise ValueError(
                f"Batch size mismatch: s_hist={s_hist.shape[0]}, a_seq={a_seq.shape[0]}"
            )
        if s_hist.shape[1] < 1:
            raise ValueError("s_hist must contain at least 1 context frame")
        if s_hist.shape[-1] != self.z_dim or a_seq.shape[-1] != self.a_dim:
            raise ValueError(
                f"Feature dim mismatch: expected z_dim={self.z_dim}, a_dim={self.a_dim}, "
                f"got {s_hist.shape[-1]}, {a_seq.shape[-1]}"
            )

        bsz, horizon, _ = a_seq.shape
        if horizon == 0:
            return s_hist.new_empty((bsz, 0, self.z_dim))

        s_win = s_hist[:, -self.max_ctx :, :]
        ctx_len = s_win.shape[1]
        a_past = torch.zeros(
            (bsz, ctx_len - 1, self.a_dim),
            device=s_hist.device,
            dtype=a_seq.dtype,
        )

        preds = []
        for step in range(horizon):
            a_cur = a_seq[:, step : step + 1, :]
            a_win = torch.cat([a_past, a_cur], dim=1) if a_past.shape[1] > 0 else a_cur
            s_next = self.forward(s_win, a_win)
            preds.append(s_next)

            s_win = torch.cat([s_win, s_next.unsqueeze(1)], dim=1)[:, -self.max_ctx :, :]
            keep_actions = s_win.shape[1] - 1
            if keep_actions > 0:
                a_past = a_win[:, -keep_actions:, :]
            else:
                a_past = a_win[:, :0, :]

        return torch.stack(preds, dim=1)


def vicreg_loss(
    z1: Tensor,
    z2: Tensor,
    sim_w: float = 25.0,
    var_w: float = 25.0,
    cov_w: float = 1.0,
    eps: float = 1e-4,
) -> Tuple[Tensor, Dict[str, float]]:
    """Standard VICReg loss: invariance MSE + hinge variance + off-diagonal covariance."""
    if z1.shape != z2.shape:
        raise ValueError(f"z1 and z2 must have identical shapes, got {tuple(z1.shape)} vs {tuple(z2.shape)}")
    if z1.ndim < 2:
        raise ValueError(f"Expected at least 2D tensors (..., D), got {tuple(z1.shape)}")

    d = z1.shape[-1]
    x1 = z1.reshape(-1, d)
    x2 = z2.reshape(-1, d)
    n = x1.shape[0]

    sim_loss = F.mse_loss(x1, x2)

    if n <= 1:
        var_loss = x1.new_tensor(0.0)
        cov_loss = x1.new_tensor(0.0)
    else:
        x1_c = x1 - x1.mean(dim=0, keepdim=True)
        x2_c = x2 - x2.mean(dim=0, keepdim=True)

        std1 = torch.sqrt(x1_c.var(dim=0, unbiased=False) + eps)
        std2 = torch.sqrt(x2_c.var(dim=0, unbiased=False) + eps)
        var_loss = 0.5 * (F.relu(1.0 - std1).mean() + F.relu(1.0 - std2).mean())

        cov1 = (x1_c.T @ x1_c) / (n - 1)
        cov2 = (x2_c.T @ x2_c) / (n - 1)
        cov_loss = 0.5 * (
            _off_diagonal(cov1).pow(2).sum() / d + _off_diagonal(cov2).pow(2).sum() / d
        )

    loss = sim_w * sim_loss + var_w * var_loss + cov_w * cov_loss
    metrics: Dict[str, float] = {
        "loss": float(loss.detach().item()),
        "sim": float(sim_loss.detach().item()),
        "var": float(var_loss.detach().item()),
        "cov": float(cov_loss.detach().item()),
    }
    return loss, metrics


def sigreg_isotropic_loss(
    z: Tensor,
    eps: float = 1e-4,
) -> Tuple[Tensor, Dict[str, float]]:
    """LeJEPA-inspired isotropic Gaussian regularizer (mean drift, unit std, off-diag cov)."""
    if z.ndim < 2:
        raise ValueError(f"Expected at least 2D tensor (..., D), got {tuple(z.shape)}")

    d = z.shape[-1]
    x = z.reshape(-1, d)
    n = x.shape[0]

    mean = x.mean(dim=0)
    mean_loss = mean.pow(2).mean()

    if n <= 1:
        var_loss = x.new_tensor(0.0)
        cov_loss = x.new_tensor(0.0)
    else:
        x_c = x - mean.unsqueeze(0)
        std = torch.sqrt(x_c.var(dim=0, unbiased=False) + eps)
        var_loss = (std - 1.0).pow(2).mean()

        cov = (x_c.T @ x_c) / (n - 1)
        cov_loss = _off_diagonal(cov).pow(2).sum() / d

    loss = mean_loss + var_loss + cov_loss
    metrics: Dict[str, float] = {
        "loss": float(loss.detach().item()),
        "mean": float(mean_loss.detach().item()),
        "var": float(var_loss.detach().item()),
        "cov": float(cov_loss.detach().item()),
    }
    return loss, metrics
