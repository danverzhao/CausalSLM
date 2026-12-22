"""Stage 1: Inverse Renderer (g^{-1}) for Causal-SLM (README Section 5).

Components:
  1. Prelude (4 causal Transformer layers): local token-level contextualization.
  2. Dynamic Concept Boundary Detector (DLCM-style):
       p_t = 0.5 * (1 - cos(W_q h_{t-1}, W_k h_t))
     with Straight-Through Gumbel-Sigmoid / Bernoulli boundary sampling and
     strictly causal STE pooling weights so gradients flow from L_NTP into W_q, W_k
     without ever leaking future tokens during autoregressive decoding.
  3. Content-Style Disentanglement:
     Projects pooled concepts c_k into Z_causal (R^{M x d_c}) and Z_style (R^{M x d_s}),
     while passing token-level Prelude hidden states to the Verbatim Skip Connection.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt

from models.components import RMSNorm, RotaryEmbedding, TransformerBlock


@dataclasses.dataclass
class InverseRendererOutput:
    prelude_hidden: torch.Tensor       # (B, T, d_model)
    z_causal: torch.Tensor             # (B, M_max, d_causal)
    z_style: torch.Tensor              # (B, M_max, d_style)
    span_ids: torch.Tensor             # (B, T) long in [0, M_b - 1]
    concept_valid_mask: torch.Tensor   # (B, M_max) bool
    boundary_probs: torch.Tensor       # (B, T) float in [0, 1]
    boundary_hard: torch.Tensor        # (B, T) float in {0, 1}
    token_start_conf: torch.Tensor     # (B, T) 1.0 in fwd, causal STE grad in bwd
    used_dlcm: bool


class DynamicBoundaryDetector(nn.Module):
    """DLCM-style adjacent cosine-dissimilarity boundary detector with STE."""

    def __init__(
        self,
        d_model: int,
        d_boundary: int = 128,
        gumbel_tau: float = 1.0,
        use_gumbel_train: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_boundary = int(d_boundary)
        self.gumbel_tau = float(gumbel_tau)
        self.use_gumbel_train = bool(use_gumbel_train)
        self.eps = float(eps)

        self.w_q = nn.Linear(d_model, d_boundary, bias=False)
        self.w_k = nn.Linear(d_model, d_boundary, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        deterministic: Optional[bool] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(boundary_probs, boundary_hard, boundary_st)` of shape `(B, T)`.

        Strict causality: position `t` depends ONLY on `h[:, t-1]` and `h[:, t]`.
        """
        b, t, _ = h.shape
        device = h.device

        # Compute cosine dissimilarity in FP32 for numerical stability
        q = self.w_q(h).float()  # (B, T, d_b)
        k = self.w_k(h).float()  # (B, T, d_b)

        p0 = torch.ones((b, 1), device=device, dtype=torch.float32)
        if t > 1:
            q_prev = q[:, :-1, :]
            k_curr = k[:, 1:, :]
            q_norm = q_prev / q_prev.norm(dim=-1, keepdim=True).clamp_min(self.eps)
            k_norm = k_curr / k_curr.norm(dim=-1, keepdim=True).clamp_min(self.eps)
            cos_sim = (q_norm * k_norm).sum(dim=-1).clamp(-1.0, 1.0)
            p_rest = 0.5 * (1.0 - cos_sim)  # (B, T-1) in [0, 1]
            p = torch.cat([p0, p_rest], dim=1)
        else:
            p = p0

        use_det = (not self.training) if deterministic is None else deterministic
        if (not use_det) and self.use_gumbel_train and t > 1:
            p_clamped = p[:, 1:].clamp(1e-4, 1.0 - 1e-4)
            logits = torch.log(p_clamped) - torch.log1p(-p_clamped)
            # Independent per-position logistic noise (strictly causal per position)
            u = torch.empty_like(logits).uniform_(1e-4, 1.0 - 1e-4)
            logistic_noise = torch.log(u) - torch.log1p(-u)
            soft_rest = torch.sigmoid((logits + logistic_noise) / self.gumbel_tau)
            hard_rest = (soft_rest >= 0.5).to(torch.float32)
            st_rest = hard_rest + (soft_rest - soft_rest.detach())

            b_hard = torch.cat([p0, hard_rest], dim=1)
            b_st = torch.cat([p0, st_rest], dim=1)
        else:
            hard_rest = (p[:, 1:] >= 0.5).to(torch.float32) if t > 1 else p0[:, :0]
            st_rest = (
                hard_rest + (p[:, 1:] - p[:, 1:].detach()) if t > 1 else p0[:, :0]
            )
            b_hard = torch.cat([p0, hard_rest], dim=1)
            b_st = torch.cat([p0, st_rest], dim=1)

        return p, b_hard, b_st


class InverseRenderer(nn.Module):
    """Stage 1: Prelude + DLCM Concept Chunker + Z_causal / Z_style Disentangler."""

    def __init__(
        self,
        d_model: int = 576,
        n_prelude_layers: int = 4,
        n_heads: int = 9,
        n_kv_heads: int = 3,
        head_dim: int = 64,
        intermediate_size: int = 1536,
        max_seq_len: int = 2048,
        rope_theta: float = 100000.0,
        rms_norm_eps: float = 1e-5,
        dropout: float = 0.0,
        d_boundary: int = 128,
        d_causal: int = 768,
        d_style: int = 192,
        use_dlcm: bool = True,
        gumbel_tau: float = 1.0,
        use_gumbel_train: bool = True,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_causal = int(d_causal)
        self.d_style = int(d_style)
        self.use_dlcm = bool(use_dlcm)
        self.gradient_checkpointing = bool(gradient_checkpointing)

        self.rotary_emb = RotaryEmbedding(
            head_dim=head_dim,
            max_seq_len=max_seq_len,
            theta=rope_theta,
        )
        self.prelude_layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    intermediate_size=intermediate_size,
                    head_dim=head_dim,
                    rms_norm_eps=rms_norm_eps,
                    dropout=dropout,
                )
                for _ in range(n_prelude_layers)
            ]
        )
        self.prelude_norm = RMSNorm(d_model, eps=rms_norm_eps)

        self.boundary_detector = DynamicBoundaryDetector(
            d_model=d_model,
            d_boundary=d_boundary,
            gumbel_tau=gumbel_tau,
            use_gumbel_train=use_gumbel_train,
        )

        # Orthogonal subspace projections: c_k -> (Z_causal, Z_style)
        self.causal_proj = nn.Linear(d_model, d_causal, bias=False)
        self.style_proj = nn.Linear(d_model, d_style, bias=False)

    def forward(
        self,
        token_embeds: torch.Tensor,
        deterministic_boundaries: Optional[bool] = None,
    ) -> InverseRendererOutput:
        b, t, d = token_embeds.shape
        device = token_embeds.device

        x = token_embeds
        cos, sin = self.rotary_emb(t, device=device, dtype=x.dtype)
        use_ckpt = self.gradient_checkpointing and self.training
        for layer in self.prelude_layers:
            if use_ckpt:
                x = ckpt.checkpoint(layer, x, cos, sin, use_reentrant=False)
            else:
                x = layer(x, cos=cos, sin=sin)
        h = self.prelude_norm(x)

        if self.use_dlcm:
            p, b_hard, b_st = self.boundary_detector(
                h, deterministic=deterministic_boundaries
            )
            # Span index k(t) = sum_{j<=t} b_hard[j] - 1 (depends strictly on <= t)
            span_ids = b_hard.long().cumsum(dim=1) - 1  # (B, T)
            num_concepts = span_ids[:, -1] + 1  # (B,)
            m_max = int(num_concepts.max().item())

            # STE weight is identically 1.0 in forward, +1/-1 grad wrt p_j in backward
            w_ste = b_hard * b_st + (1.0 - b_hard) * (1.0 - b_st)  # (B, T)
            h_weighted = h * w_ste.to(h.dtype).unsqueeze(-1)

            # Vectorized span mean pooling into (B, M_max, D)
            concept_sum = torch.zeros(
                (b, m_max, d), device=device, dtype=h.dtype
            )
            idx_expand = span_ids.unsqueeze(-1).expand(-1, -1, d)
            concept_sum.scatter_add_(dim=1, index=idx_expand, src=h_weighted)

            ones = torch.ones((b, t), device=device, dtype=torch.float32)
            span_counts = torch.zeros((b, m_max), device=device, dtype=torch.float32)
            span_counts.scatter_add_(dim=1, index=span_ids, src=ones)

            concept_valid_mask = span_counts > 0.5  # (B, M_max)
            concepts = concept_sum / span_counts.clamp_min(1.0).to(h.dtype).unsqueeze(-1)

            # Gather start-token boundary STE confidence b_st[a_{k(t)}] for each token t.
            # Since a_{k(t)} <= t, this is 100% strictly causal and equals 1.0 in forward.
            start_conf_per_concept = torch.zeros(
                (b, m_max), device=device, dtype=torch.float32
            )
            start_conf_per_concept.scatter_add_(
                dim=1, index=span_ids, src=b_hard * b_st
            )
            token_start_conf = torch.gather(
                start_conf_per_concept, dim=1, index=span_ids
            )
        else:
            # Ablation (--no_dlcm): 1-to-1 token concepts (M = T)
            p = torch.ones((b, t), device=device, dtype=torch.float32)
            b_hard = p
            span_ids = (
                torch.arange(t, device=device, dtype=torch.long)
                .unsqueeze(0)
                .expand(b, -1)
            )
            concept_valid_mask = torch.ones((b, t), device=device, dtype=torch.bool)
            concepts = h
            token_start_conf = p

        z_causal = self.causal_proj(concepts)
        z_style = self.style_proj(concepts)

        # Keep padded concept slots strictly zeroed
        if self.use_dlcm:
            valid_f = concept_valid_mask.unsqueeze(-1)
            z_causal = z_causal * valid_f.to(z_causal.dtype)
            z_style = z_style * valid_f.to(z_style.dtype)

        return InverseRendererOutput(
            prelude_hidden=h,
            z_causal=z_causal,
            z_style=z_style,
            span_ids=span_ids,
            concept_valid_mask=concept_valid_mask,
            boundary_probs=p,
            boundary_hard=b_hard,
            token_start_conf=token_start_conf,
            used_dlcm=self.use_dlcm,
        )
