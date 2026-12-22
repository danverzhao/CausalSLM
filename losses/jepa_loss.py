"""JEPA-Style EMA Latent Predictive Auxiliary Loss (`L_JEPA`, Zero Inference Cost).

Implements Section 3.3 of `proposed_architectures.md`:
  - Maintains a lightweight stop-gradient EMA copy of the core output projection
    (`ema_proj`: d_core -> d_target, updated via `ema <- decay * ema + (1 - decay) * online`).
  - A small 2-layer MLP predictor `P_phi(Z_t)` predicts future EMA latent states
    `stopgrad(Z_bar_{t+delta})` across horizons `delta in {1, 4}`:
        L_JEPA = mean_{delta} (1 - cos(P_phi(Z_t, delta), stopgrad(Z_bar_{t+delta})))
  - Completely skipped at eval/inference (zero runtime overhead).
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class JEPALatentAuxiliary(nn.Module):
    """Train-only EMA latent predictive objective over Core hidden states."""

    def __init__(
        self,
        d_core: int = 768,
        d_target: int = 576,
        predictor_hidden: int = 384,
        horizons: Sequence[int] = (1, 4),
        ema_decay: float = 0.996,
    ) -> None:
        super().__init__()
        self.d_core = int(d_core)
        self.d_target = int(d_target)
        self.horizons: Tuple[int, ...] = tuple(int(h) for h in horizons)
        self.ema_decay = float(ema_decay)

        # Non-trainable EMA copy of the model's `out_proj` (d_core -> d_model)
        self.ema_proj = nn.Linear(self.d_core, self.d_target, bias=False)
        for p in self.ema_proj.parameters():
            p.requires_grad_(False)

        # Lightweight 2-layer MLP predictor outputting predictions for all horizons
        self.predictor_in = nn.Linear(self.d_core, predictor_hidden, bias=True)
        self.predictor_heads = nn.ModuleList(
            [nn.Linear(predictor_hidden, self.d_target, bias=False) for _ in self.horizons]
        )

    @torch.no_grad()
    def sync_from_online(self, online_proj: nn.Linear) -> None:
        """Initialize EMA projection weights exactly from `online_proj`."""
        self.ema_proj.weight.copy_(online_proj.weight.detach())

    @torch.no_grad()
    def update_ema(self, online_proj: nn.Linear) -> None:
        """Update EMA projection: theta_ema <- decay * theta_ema + (1 - decay) * theta."""
        d = self.ema_decay
        self.ema_proj.weight.mul_(d).add_(online_proj.weight.detach(), alpha=1.0 - d)

    def forward(self, z_core_normed: torch.Tensor) -> torch.Tensor:
        """Compute multi-horizon cosine JEPA loss over `z_core_normed` `(B, T, d_core)`."""
        seq_len = z_core_normed.shape[1]
        with torch.no_grad():
            z_ema = self.ema_proj(z_core_normed.detach()).float()  # (B, T, d_target)

        h = F.silu(self.predictor_in(z_core_normed))
        losses = []
        for head, delta in zip(self.predictor_heads, self.horizons):
            if delta <= 0 or seq_len <= delta:
                continue
            pred = head(h[:, :-delta, :]).float()
            target = z_ema[:, delta:, :]
            cos = F.cosine_similarity(pred, target, dim=-1, eps=1e-6)
            losses.append((1.0 - cos).mean())

        if not losses:
            return torch.zeros((), device=z_core_normed.device, dtype=torch.float32)
        return torch.stack(losses).mean()
