"""Model B: End-to-End Causal-SLM Assembly (README Sections 5 & 6).

3-stage pure-weight architecture (~135M parameters, matched to SmolLM2-135M):
  1. InverseRenderer (g^{-1}): 4-layer Prelude + DLCM boundary chunker + Z_causal/Z_style split
  2. NestedFunctionEngine (F): K=16 Latent Slots + HRM H/L Looped Core + Zero-Init Gates + ACT Halting
  3. SurfaceRenderer (g): Causal right-shifted upsampler + Verbatim Skip + 4-layer Coda + tied LM head

Composite objective:
  L_total = L_NTP + lambda_stp * L_STP + lambda_comp * L_comp + lambda_halt * L_halt
            (+ lambda_moe * L_moe if use_moe) (+ lambda_ortho * L_ortho if lambda_ortho > 0)
"""

from __future__ import annotations

import dataclasses
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from losses.aux_losses import (
    act_ponder_loss,
    compression_rate_loss,
    subspace_orthogonality_loss,
)
from losses.chunked_ce import fused_linear_cross_entropy
from losses.stp_loss import geodesic_stp_loss, loop_trajectory_stp_loss
from models.components import ModelOutput, init_llama_weights
from models.inverse_renderer import InverseRenderer
from models.looped_engine import NestedFunctionEngine
from models.surface_renderer import SurfaceRenderer


@dataclasses.dataclass
class CausalSLMConfig:
    # Shared token-space dimensions (matches SmolLM2-135M embeddings)
    vocab_size: int = 49152
    d_model: int = 576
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

    # Stage 1: Inverse Renderer (Prelude + DLCM + Content/Style split)
    n_prelude_layers: int = 4
    d_boundary: int = 128
    d_causal: int = 768
    d_style: int = 192
    use_dlcm: bool = True
    gumbel_tau: float = 1.0
    use_gumbel_train: bool = True
    target_compression_ratio: float = 3.0

    # Stage 2: Nested Zoomable Function Engine (HRM H/L Core + Slots + Halting)
    n_h_layers: int = 6
    n_l_layers: int = 6
    core_n_heads: int = 12
    core_n_kv_heads: int = 4
    core_head_dim: int = 64
    core_intermediate_size: int = 2048
    n_latent_slots: int = 16
    use_latent_slots: bool = True
    n_micro_steps: int = 1
    max_loops: int = 4
    fixed_loops: int = 0       # 0 = adaptive/random deep supervision; >0 = fixed loop ablation
    use_halting: bool = True
    halting_eps: float = 0.01
    halting_threshold: float = 0.5
    target_loops: float = 2.5  # >0 = target-loop budget loss (prevents k=1.0 collapse)
    gate_init_bias: float = -2.0
    one_step_grad: bool = False
    max_grad_loops: int = 3

    # Optional Sparse MoE in Micro L-Module
    use_moe: bool = False
    moe_num_experts: int = 8
    moe_top_k: int = 2
    moe_intermediate_size: int = 1024

    # Stage 3: Surface Renderer (Upsampler + Verbatim Skip + Coda)
    n_coda_layers: int = 4
    use_verbatim_skip: bool = True

    # Composite objective weights & toggles
    use_stp: bool = True
    lambda_stp: float = 0.02
    stp_strides: Tuple[int, ...] = (1,)
    stp_loop_weight: float = 0.5
    lambda_comp: float = 0.05
    lambda_halt: float = 0.01
    lambda_moe: float = 0.01
    lambda_ortho: float = 0.001

    # Memory / kernel controls
    gradient_checkpointing: bool = False
    ce_chunk_size: int = 512

    @classmethod
    def from_dict(cls, cfg: dict) -> "CausalSLMConfig":
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in cfg.items() if k in valid_fields}
        if "stp_strides" in filtered and isinstance(filtered["stp_strides"], list):
            filtered["stp_strides"] = tuple(int(s) for s in filtered["stp_strides"])
        return cls(**filtered)


class CausalSLM(nn.Module):
    """End-to-end Causal-SLM: Inverse Renderer -> Nested Function Engine -> Surface Renderer."""

    supports_force_loops: bool = True

    def __init__(self, config: CausalSLMConfig) -> None:
        super().__init__()
        self.config = config

        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)

        self.inverse_renderer = InverseRenderer(
            d_model=config.d_model,
            n_prelude_layers=config.n_prelude_layers,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
            head_dim=config.head_dim,
            intermediate_size=config.intermediate_size,
            max_seq_len=config.max_seq_len,
            rope_theta=config.rope_theta,
            rms_norm_eps=config.rms_norm_eps,
            dropout=config.dropout,
            d_boundary=config.d_boundary,
            d_causal=config.d_causal,
            d_style=config.d_style,
            use_dlcm=config.use_dlcm,
            gumbel_tau=config.gumbel_tau,
            use_gumbel_train=config.use_gumbel_train,
            gradient_checkpointing=config.gradient_checkpointing,
        )

        self.looped_engine = NestedFunctionEngine(
            d_causal=config.d_causal,
            n_h_layers=config.n_h_layers,
            n_l_layers=config.n_l_layers,
            n_heads=config.core_n_heads,
            n_kv_heads=config.core_n_kv_heads,
            head_dim=config.core_head_dim,
            core_intermediate_size=config.core_intermediate_size,
            max_seq_len=config.max_seq_len,
            rope_theta=config.rope_theta,
            rms_norm_eps=config.rms_norm_eps,
            dropout=config.dropout,
            n_latent_slots=config.n_latent_slots,
            use_latent_slots=config.use_latent_slots,
            n_micro_steps=config.n_micro_steps,
            max_loops=config.max_loops,
            fixed_loops=config.fixed_loops,
            use_halting=config.use_halting,
            halting_eps=config.halting_eps,
            halting_threshold=config.halting_threshold,
            gate_init_bias=config.gate_init_bias,
            one_step_grad=config.one_step_grad,
            max_grad_loops=config.max_grad_loops,
            use_moe=config.use_moe,
            moe_num_experts=config.moe_num_experts,
            moe_top_k=config.moe_top_k,
            moe_intermediate_size=config.moe_intermediate_size,
            gradient_checkpointing=config.gradient_checkpointing,
        )

        self.surface_renderer = SurfaceRenderer(
            d_model=config.d_model,
            d_causal=config.d_causal,
            d_style=config.d_style,
            n_coda_layers=config.n_coda_layers,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
            head_dim=config.head_dim,
            intermediate_size=config.intermediate_size,
            max_seq_len=config.max_seq_len,
            rope_theta=config.rope_theta,
            rms_norm_eps=config.rms_norm_eps,
            dropout=config.dropout,
            use_verbatim_skip=config.use_verbatim_skip,
            gradient_checkpointing=config.gradient_checkpointing,
        )

        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        total_depth = (
            config.n_prelude_layers
            + config.n_h_layers
            + config.n_l_layers
            + config.n_coda_layers
        )
        init_llama_weights(
            self,
            initializer_range=config.initializer_range,
            n_residual_layers=total_depth,
        )
        # Re-apply specialized initializations after generic Llama init
        nn.init.normal_(self.looped_engine.gate_l.proj.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.looped_engine.gate_l.proj.bias, float(config.gate_init_bias))
        nn.init.normal_(self.looped_engine.gate_h.proj.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.looped_engine.gate_h.proj.bias, float(config.gate_init_bias))
        nn.init.normal_(self.looped_engine.halt_head.head.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.looped_engine.halt_head.head.bias, -1.0)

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
        force_loops: Optional[int] = None,
        deterministic_boundaries: Optional[bool] = None,
    ) -> ModelOutput:
        _, seq_len = input_ids.shape
        embeds = self.embed_tokens(input_ids)

        # Stage 1: Inverse Renderer (g^{-1})
        inv_out = self.inverse_renderer(
            embeds,
            deterministic_boundaries=deterministic_boundaries,
        )

        # Stage 2: Nested Zoomable Function Engine (F)
        eng_out = self.looped_engine(
            z_causal=inv_out.z_causal,
            concept_valid_mask=inv_out.concept_valid_mask,
            force_loops=force_loops,
        )

        # Stage 3: Surface Renderer (g)
        final_hidden = self.surface_renderer(
            z_causal_out=eng_out.z_out,
            z_style=inv_out.z_style,
            prelude_hidden=inv_out.prelude_hidden,
            span_ids=inv_out.span_ids,
            token_start_conf=inv_out.token_start_conf,
            used_dlcm=inv_out.used_dlcm,
        )

        aux_losses: Dict[str, torch.Tensor] = {}
        metrics: Dict[str, float] = {}

        # Diagnostics: compression & adaptive looping
        if inv_out.used_dlcm and seq_len > 1:
            mean_b_hard = float(inv_out.boundary_hard[:, 1:].mean().item())
            mean_concepts = float(inv_out.concept_valid_mask.float().sum(dim=1).mean().item())
            metrics["boundary_rate"] = mean_b_hard
            metrics["compression_ratio"] = float(seq_len) / max(mean_concepts, 1.0)
        else:
            metrics["boundary_rate"] = 1.0
            metrics["compression_ratio"] = 1.0
        metrics["avg_loops"] = float(eng_out.avg_loops)
        metrics["loops_executed"] = float(eng_out.loops_executed)

        # Semantic Tube Prediction (L_STP) on final hidden states + loop trajectory
        stp_detach = (not self.config.use_stp) or (self.config.lambda_stp == 0.0)
        stp_token = geodesic_stp_loss(
            final_hidden,
            strides=self.config.stp_strides,
            detach=stp_detach,
        )
        if (
            self.config.use_stp
            and self.config.stp_loop_weight > 0.0
            and len(eng_out.loop_states) >= 3
        ):
            stp_loop = loop_trajectory_stp_loss(eng_out.loop_states)
            stp_loss = stp_token + self.config.stp_loop_weight * stp_loop
        else:
            stp_loss = stp_token
        metrics["stp_loss"] = float(stp_loss.detach().item())

        # Compression rate regularizer (L_comp)
        if inv_out.used_dlcm and seq_len > 1:
            comp_loss = compression_rate_loss(
                inv_out.boundary_probs[:, 1:],
                target_compression_ratio=self.config.target_compression_ratio,
            )
        else:
            comp_loss = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        aux_losses["comp_loss"] = comp_loss
        metrics["comp_loss"] = float(comp_loss.detach().item())

        # Halting / target-loop budget regularizer (L_halt)
        if self.config.use_halting:
            halt_loss = act_ponder_loss(
                eng_out.ponder_cost,
                valid_mask=inv_out.concept_valid_mask,
                target_loops=(
                    self.config.target_loops if self.config.target_loops > 0.0 else None
                ),
            )
        else:
            halt_loss = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        aux_losses["halt_loss"] = halt_loss
        metrics["halt_loss"] = float(halt_loss.detach().item())

        # MoE load balancing loss (when use_moe=True)
        if self.config.use_moe:
            aux_losses["moe_loss"] = eng_out.moe_aux_loss
            metrics["moe_loss"] = float(eng_out.moe_aux_loss.detach().item())

        # Subspace orthogonality regularizer (Z_causal vs Z_style)
        if self.config.lambda_ortho > 0.0:
            ortho_loss = subspace_orthogonality_loss(
                self.inverse_renderer.causal_proj.weight,
                self.inverse_renderer.style_proj.weight,
            )
            aux_losses["ortho_loss"] = ortho_loss
            metrics["ortho_loss"] = float(ortho_loss.detach().item())

        ntp_loss: Optional[torch.Tensor] = None
        total_loss: Optional[torch.Tensor] = None
        logits: Optional[torch.Tensor] = None

        if targets is not None:
            ntp_loss = fused_linear_cross_entropy(
                hidden_states=final_hidden,
                lm_head_weight=self.lm_head.weight,
                targets=targets,
                chunk_size=self.config.ce_chunk_size,
            )
            total_loss = ntp_loss
            if self.config.use_stp and self.config.lambda_stp > 0.0:
                total_loss = total_loss + self.config.lambda_stp * stp_loss
            if inv_out.used_dlcm and self.config.lambda_comp > 0.0:
                total_loss = total_loss + self.config.lambda_comp * comp_loss
            if self.config.use_halting and self.config.lambda_halt > 0.0:
                total_loss = total_loss + self.config.lambda_halt * halt_loss
            if self.config.use_moe and self.config.lambda_moe > 0.0:
                total_loss = total_loss + self.config.lambda_moe * eng_out.moe_aux_loss
            if self.config.lambda_ortho > 0.0:
                total_loss = total_loss + self.config.lambda_ortho * aux_losses["ortho_loss"]
            metrics["ntp_loss"] = float(ntp_loss.detach().item())

        if return_logits or targets is None:
            logits = self.lm_head(final_hidden)

        return ModelOutput(
            loss=total_loss,
            ntp_loss=ntp_loss,
            stp_loss=stp_loss,
            aux_losses=aux_losses,
            metrics=metrics,
            hidden_states=final_hidden if return_hidden_states else None,
            logits=logits,
        )
