"""Stage 3: Surface Renderer (g) for Causal-SLM (README Section 5).

Components:
  1. Strictly Causal Concept Upsampler:
       When DLCM chunking is active, shifts completed concepts right by 1
       (prepending learnable BOS causal/style vectors) so token t in span S_k
       receives Z'_{k-1} and Z_{style, k-1}, strictly depending only on tokens < a_k <= t.
       Zero future-token leakage is possible by construction.
  2. Merge + Gated Prelude Verbatim Skip:
       Fuses [Z'_up, Z_style_up] into d_model and merges the Prelude token stream
       via a learned per-token gate to preserve exact factual/mid-concept recall.
  3. Coda (4 causal Transformer layers) + final RMSNorm -> feeds tied LM head.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt

from models.components import RMSNorm, RotaryEmbedding, TransformerBlock


class SurfaceRenderer(nn.Module):
    """Stage 3: Causal Upsampler + Verbatim Skip Merge + 4-Layer Coda."""

    def __init__(
        self,
        d_model: int = 576,
        d_causal: int = 768,
        d_style: int = 192,
        n_coda_layers: int = 4,
        n_heads: int = 9,
        n_kv_heads: int = 3,
        head_dim: int = 64,
        intermediate_size: int = 1536,
        max_seq_len: int = 2048,
        rope_theta: float = 100000.0,
        rms_norm_eps: float = 1e-5,
        dropout: float = 0.0,
        use_verbatim_skip: bool = True,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_causal = int(d_causal)
        self.d_style = int(d_style)
        self.use_verbatim_skip = bool(use_verbatim_skip)
        self.gradient_checkpointing = bool(gradient_checkpointing)

        # Learnable BOS concept embeddings for span k = 0 when DLCM right-shifts by 1
        self.bos_causal = nn.Parameter(torch.randn(1, 1, d_causal) * 0.02)
        self.bos_style = nn.Parameter(torch.randn(1, 1, d_style) * 0.02)

        self.merge_proj = nn.Linear(d_causal + d_style, d_model, bias=False)
        self.merge_norm = RMSNorm(d_model, eps=rms_norm_eps)

        # Gated Verbatim Skip Connection from Prelude -> Surface Renderer
        self.verbatim_skip_gate = nn.Linear(d_model * 2, d_model, bias=True)

        self.rotary_emb = RotaryEmbedding(
            head_dim=head_dim,
            max_seq_len=max_seq_len,
            theta=rope_theta,
        )
        self.coda_layers = nn.ModuleList(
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
                for _ in range(n_coda_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model, eps=rms_norm_eps)

    def forward(
        self,
        z_causal_out: torch.Tensor,
        z_style: torch.Tensor,
        prelude_hidden: torch.Tensor,
        span_ids: torch.Tensor,
        token_start_conf: torch.Tensor,
        used_dlcm: bool = True,
    ) -> torch.Tensor:
        """Upsample causal concepts, fuse style + verbatim skip, and run Coda.

        Returns:
            Final normalized hidden states of shape `(B, T, d_model)`.
        """
        b, t, _ = prelude_hidden.shape
        device = prelude_hidden.device

        if used_dlcm:
            # Right-shift concepts by 1 via prepended BOS concept:
            # token t in span k gathers index k -> (BOS if k == 0 else concept k - 1).
            # Every token in concept k - 1 ended strictly before span k began (<= t).
            bos_c = self.bos_causal.to(z_causal_out.dtype).expand(b, -1, -1)
            bos_s = self.bos_style.to(z_style.dtype).expand(b, -1, -1)
            z_c_shifted = torch.cat([bos_c, z_causal_out], dim=1)  # (B, M+1, d_c)
            z_s_shifted = torch.cat([bos_s, z_style], dim=1)       # (B, M+1, d_s)

            idx_c = span_ids.unsqueeze(-1).expand(-1, -1, self.d_causal)
            idx_s = span_ids.unsqueeze(-1).expand(-1, -1, self.d_style)
            z_c_up = torch.gather(z_c_shifted, dim=1, index=idx_c)
            z_s_up = torch.gather(z_s_shifted, dim=1, index=idx_s)

            # Multiply by causal STE boundary confidence (= 1.0 in fwd, grad in bwd)
            z_c_up = z_c_up * token_start_conf.to(z_c_up.dtype).unsqueeze(-1)
        else:
            # 1-to-1 token concepts (no future tokens in span -> direct alignment)
            z_c_up = z_causal_out
            z_s_up = z_style

        merged = self.merge_norm(self.merge_proj(torch.cat([z_c_up, z_s_up], dim=-1)))

        if self.use_verbatim_skip:
            gate = torch.sigmoid(
                self.verbatim_skip_gate(torch.cat([merged, prelude_hidden], dim=-1))
            )
            x = merged + gate * prelude_hidden
        else:
            x = merged

        cos, sin = self.rotary_emb(t, device=device, dtype=x.dtype)
        use_ckpt = self.gradient_checkpointing and self.training
        for layer in self.coda_layers:
            if use_ckpt:
                x = ckpt.checkpoint(layer, x, cos, sin, use_reentrant=False)
            else:
                x = layer(x, cos=cos, sin=sin)

        return self.final_norm(x)
