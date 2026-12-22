"""Geodesic Semantic Tube Prediction (STP) loss.

Enforces locally linear, low-curvature hidden-state trajectories:
    L_STP = 1 - cos(h_t - h_r, h_r - h_s),   s < r < t
with zero inference overhead (README Sections 4 & 6).
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F


def geodesic_stp_loss(
    hidden_states: torch.Tensor,
    strides: Sequence[int] = (1,),
    eps: float = 1e-6,
    detach: bool = False,
) -> torch.Tensor:
    """Compute Semantic Tube Prediction (STP) loss along sequence dim `T`.

    Args:
        hidden_states: Tensor of shape `(B, T, D)`.
        strides: One or more positive integer steps `delta` forming triplets
            `(s, r, t) = (i, i + delta, i + 2 * delta)`.
        eps: Numerical stability epsilon for L2 normalization.
        detach: If True, detach `hidden_states` before computing (passive logging
            for the dense Baseline model).

    Returns:
        Scalar FP32 tensor in `[0, 2]`.
    """
    if hidden_states.ndim != 3:
        raise ValueError(
            f"Expected hidden_states of shape (B, T, D), got {tuple(hidden_states.shape)}"
        )

    h = hidden_states.detach() if detach else hidden_states
    h_f = h.float()
    seq_len = h_f.shape[1]

    losses = []
    for delta in strides:
        if delta <= 0:
            raise ValueError(f"STP stride must be positive, got {delta}")
        if seq_len < 2 * delta + 1:
            continue
        h_s = h_f[:, : seq_len - 2 * delta, :]
        h_r = h_f[:, delta : seq_len - delta, :]
        h_t = h_f[:, 2 * delta :, :]

        v_prev = h_r - h_s
        v_next = h_t - h_r

        # Normalize with explicit eps so near-zero deltas don't produce NaN gradients
        v_prev_norm = v_prev / v_prev.norm(dim=-1, keepdim=True).clamp_min(eps)
        v_next_norm = v_next / v_next.norm(dim=-1, keepdim=True).clamp_min(eps)
        cos_sim = (v_next_norm * v_prev_norm).sum(dim=-1).clamp(-1.0, 1.0)
        losses.append((1.0 - cos_sim).mean())

    if not losses:
        return torch.zeros((), device=hidden_states.device, dtype=torch.float32)

    return torch.stack(losses).mean()


def loop_trajectory_stp_loss(
    loop_states: Sequence[torch.Tensor],
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute STP loss across consecutive recurrent loop states Z^(0), ..., Z^(K).

    Args:
        loop_states: Sequence of tensors, each of shape `(B, M, D)`.

    Returns:
        Scalar FP32 tensor (0.0 if fewer than 3 states are provided).
    """
    if len(loop_states) < 3:
        device = loop_states[0].device if loop_states else torch.device("cpu")
        return torch.zeros((), device=device, dtype=torch.float32)

    # Stack along trajectory dim -> (B * M, K, D) and reuse geodesic_stp_loss
    stacked = torch.stack(list(loop_states), dim=2)  # (B, M, K, D)
    b, m, k, d = stacked.shape
    return geodesic_stp_loss(stacked.reshape(b * m, k, d), strides=(1,), eps=eps)
