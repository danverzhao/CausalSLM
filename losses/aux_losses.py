"""Auxiliary training losses for Causal-SLM (README Section 6).

Includes:
  - Compression Rate Regularizer (L_comp): keeps average boundary rate near 1 / R
  - ACT Ponder / Halting Regularizer (L_halt): penalizes unnecessary extra loops
  - Sparse MoE Load-Balancing Loss (L_moe): Switch-style expert balance when --use_moe
  - Subspace Orthogonality Loss (L_ortho): separates Z_causal and Z_style projections
"""

from __future__ import annotations

import torch


def compression_rate_loss(
    boundary_probs: torch.Tensor,
    target_compression_ratio: float = 3.0,
) -> torch.Tensor:
    """H-Net ratio loss locking BOTH hard threshold cut rate (p >= 0.5) and soft
    probability mass to target rate `1 / R`.

    A naive `(mean(p) - 1/R)^2` loss has a degenerate minimum where `p_t = 1/R < 0.5`
    everywhere, causing eval boundary collapse under the `p_t >= 0.5` cut rule.
    The H-Net ratio loss:
        L_ratio = (R / (R - 1)) * ((R - 1) * F * G + (1 - F) * (1 - G))
    where `F = mean(I[p_t >= 0.5]).detach()` and `G = mean(p_t)` has zero gradient
    if and only if the actual hard cut rate `F == 1 / R`, preventing eval collapse.

    Args:
        boundary_probs: Soft boundary probabilities `p_t` of shape `(B, T)` or `(B, T-1)`.
        target_compression_ratio: Target tokens-per-concept ratio `R` (e.g. 2.0–4.0).

    Returns:
        Scalar FP32 ratio loss.
    """
    if target_compression_ratio <= 0.0:
        raise ValueError(
            f"target_compression_ratio must be positive, got {target_compression_ratio}"
        )
    if boundary_probs.numel() == 0:
        return torch.zeros((), device=boundary_probs.device, dtype=torch.float32)

    p = boundary_probs.float()
    g_soft = p.mean()
    r = float(target_compression_ratio)
    if r <= 1.0:
        return (1.0 - g_soft).pow(2)

    f_hard = (p >= 0.5).float().mean().detach()
    return (r / (r - 1.0)) * (
        (r - 1.0) * f_hard * g_soft + (1.0 - f_hard) * (1.0 - g_soft)
    )


def act_ponder_loss(
    ponder_cost: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    target_loops: float | None = None,
) -> torch.Tensor:
    """ACT ponder / target-loop budget loss over valid (non-padded) concepts.

    When `target_loops` is set (e.g. `2.5`), penalizes squared deviation of the
    batch-mean expected loop depth from `target_loops`:
        L_halt = (mean(ponder_cost) - target_loops)^2
    This prevents monotonic collapse to `k = 1.0` while still rewarding the
    halting head for shifting loop compute from easy spans (k=1) to surprising
    multi-hop spans (k=3..4). When `target_loops` is None or <= 0, falls back
    to the standard linear ACT ponder cost `mean(ponder_cost)`.
    """
    cost = ponder_cost.float()
    if valid_mask is not None:
        mask = valid_mask.to(dtype=torch.float32)
        denom = mask.sum().clamp_min(1.0)
        mean_cost = (cost * mask).sum() / denom
    else:
        mean_cost = cost.mean()

    if target_loops is not None and float(target_loops) > 0.0:
        return (mean_cost - float(target_loops)).pow(2)
    return mean_cost


def moe_load_balancing_loss(
    router_probs: torch.Tensor,
    expert_indices: torch.Tensor,
    num_experts: int,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Switch-Transformer auxiliary load balancing loss: `N * sum_i f_i * P_i`.

    Args:
        router_probs: Softmax routing probabilities of shape `(B, S, E)`.
        expert_indices: Selected top-k expert indices of shape `(B, S, K_top)`.
        num_experts: Total number of experts `E`.
        valid_mask: Optional boolean mask `(B, S)` indicating non-padded positions.
    """
    probs = router_probs.float()
    if valid_mask is not None:
        mask = valid_mask.to(dtype=torch.float32).unsqueeze(-1)  # (B, S, 1)
        denom = mask.sum().clamp_min(1.0)
        mean_prob = (probs * mask).sum(dim=(0, 1)) / denom  # (E,)

        # Fraction of top-k assignments routed to each expert
        one_hot = torch.nn.functional.one_hot(
            expert_indices, num_classes=num_experts
        ).float()  # (B, S, K_top, E)
        frac_per_pos = one_hot.mean(dim=2)  # (B, S, E)
        frac_routed = (frac_per_pos * mask).sum(dim=(0, 1)) / denom  # (E,)
    else:
        mean_prob = probs.mean(dim=(0, 1))
        one_hot = torch.nn.functional.one_hot(
            expert_indices, num_classes=num_experts
        ).float()
        frac_routed = one_hot.mean(dim=(0, 1, 2))

    return float(num_experts) * (frac_routed * mean_prob).sum()


def subspace_orthogonality_loss(
    w_causal: torch.Tensor,
    w_style: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Encourage row spaces of `W_causal` and `W_style` to be orthogonal.

    Args:
        w_causal: Weight matrix of shape `(d_causal, d_model)`.
        w_style: Weight matrix of shape `(d_style, d_model)`.
    """
    wc = w_causal.float()
    ws = w_style.float()
    wc_norm = wc / wc.norm(dim=-1, keepdim=True).clamp_min(eps)
    ws_norm = ws / ws.norm(dim=-1, keepdim=True).clamp_min(eps)
    gram = torch.matmul(wc_norm, ws_norm.transpose(0, 1))  # (d_causal, d_style)
    return gram.pow(2).mean()
