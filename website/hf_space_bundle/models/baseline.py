"""Model A: Parameter-matched SmolLM2-135M Dense Transformer Baseline (README Section 4).

Architecture:
  - 30 Transformer layers, d_model=576, 9 query heads / 3 KV heads (head_dim=64)
  - SwiGLU FFN (intermediate_size=1536), pre-norm RMSNorm, RoPE (theta=100000.0)
  - Tied input/output embeddings (vocab_size=49,152) -> 134,515,008 parameters
  - Passive Semantic Tube Prediction (L_STP) diagnostic logging (detached, lambda=0)
"""

from __future__ import annotations

import dataclasses
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt

from losses.chunked_ce import fused_linear_cross_entropy
from losses.stp_loss import geodesic_stp_loss
from models.components import (
    ModelOutput,
    RMSNorm,
    RotaryEmbedding,
    TransformerBlock,
    init_llama_weights,
)


@dataclasses.dataclass
class BaselineConfig:
    vocab_size: int = 49152
    d_model: int = 576
    n_layers: int = 30
    n_heads: int = 9
    n_kv_heads: int = 3
    head_dim: int = 64
    intermediate_size: int = 1536
    max_seq_len: int = 2048
    rope_theta: float = 100000.0
    rms_norm_eps: float = 1e-5
    dropout: float = 0.0
    tie_word_embeddings: bool = True
    initializer_range: float = 0.02
    gradient_checkpointing: bool = False
    ce_chunk_size: int = 512
    # Passive STP diagnostic logging (lambda_stp == 0.0 => detached from gradients)
    log_stp: bool = True
    lambda_stp: float = 0.0
    stp_strides: Tuple[int, ...] = (1,)

    @classmethod
    def from_dict(cls, cfg: dict) -> "BaselineConfig":
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in cfg.items() if k in valid_fields}
        if "stp_strides" in filtered and isinstance(filtered["stp_strides"], list):
            filtered["stp_strides"] = tuple(int(s) for s in filtered["stp_strides"])
        return cls(**filtered)


class BaselineTransformer(nn.Module):
    """SmolLM2-135M dense decoder-only Transformer baseline."""

    def __init__(self, config: BaselineConfig) -> None:
        super().__init__()
        self.config = config

        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.rotary_emb = RotaryEmbedding(
            head_dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    n_kv_heads=config.n_kv_heads,
                    intermediate_size=config.intermediate_size,
                    head_dim=config.head_dim,
                    rms_norm_eps=config.rms_norm_eps,
                    dropout=config.dropout,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        init_llama_weights(
            self,
            initializer_range=config.initializer_range,
            n_residual_layers=config.n_layers,
        )

        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def count_parameters(self, trainable_only: bool = False) -> int:
        """Return unique parameter count (respecting tied embeddings)."""
        seen = set()
        total = 0
        for p in self.parameters():
            if trainable_only and not p.requires_grad:
                continue
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                total += p.numel()
        return total

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_logits: bool = False,
        return_hidden_states: bool = False,
    ) -> ModelOutput:
        _, seq_len = input_ids.shape
        x = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(seq_len, device=x.device, dtype=x.dtype)

        use_ckpt = self.config.gradient_checkpointing and self.training
        for layer in self.layers:
            if use_ckpt:
                x = ckpt.checkpoint(
                    layer,
                    x,
                    cos,
                    sin,
                    use_reentrant=False,
                )
            else:
                x = layer(x, cos=cos, sin=sin)

        hidden = self.norm(x)

        ntp_loss: Optional[torch.Tensor] = None
        total_loss: Optional[torch.Tensor] = None
        stp_loss: Optional[torch.Tensor] = None
        logits: Optional[torch.Tensor] = None
        metrics: dict[str, float] = {}

        if self.config.log_stp:
            detach_stp = self.config.lambda_stp == 0.0
            stp_loss = geodesic_stp_loss(
                hidden,
                strides=self.config.stp_strides,
                detach=detach_stp,
            )
            metrics["stp_loss"] = float(stp_loss.detach().item())

        if targets is not None:
            ntp_loss = fused_linear_cross_entropy(
                hidden_states=hidden,
                lm_head_weight=self.lm_head.weight,
                targets=targets,
                chunk_size=self.config.ce_chunk_size,
            )
            total_loss = ntp_loss
            if stp_loss is not None and self.config.lambda_stp > 0.0:
                total_loss = total_loss + self.config.lambda_stp * stp_loss
            metrics["ntp_loss"] = float(ntp_loss.detach().item())

        if return_logits or targets is None:
            logits = self.lm_head(hidden)

        return ModelOutput(
            loss=total_loss,
            ntp_loss=ntp_loss,
            stp_loss=stp_loss,
            metrics=metrics,
            hidden_states=hidden if return_hidden_states else None,
            logits=logits,
        )
