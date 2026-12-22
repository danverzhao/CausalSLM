"""Architecture 2: Hybrid Gated-DeltaNet + Attention Looped Model (`Delta-MoR`).

Implements Section 3 of `proposed_architectures.md` (~134.87M inference params,
parameter-matched within +0.26% of SmolLM2-135M Baseline):

  1. Tied Token Embeddings (49,152 x 576)
  2. Prelude: 4x Causal GQA TransformerBlock (d=576) + RMSNorm
  3. Core Entry Projection: `in_proj` (576 -> 768) -> Immutable Input Anchor `X_0`
  4. Hybrid 2:1 Input-Anchored Looped Core (12 layers: 6L + 6H, d_core=768,
     pattern `[DeltaNet, DeltaNet, GQA] x 4` = 8 Gated DeltaNet + 4 Causal GQA):
       - Per-loop Input-Anchor Re-Injection (`anchor_gate`)
       - Gated DeltaNet layers maintain explicit erase-and-write matrix working
         memory `S_t` and emit dimensionless per-token surprise `||e_t|| / ||v_t||`
       - Interleaved Causal GQA layers preserve lossless arbitrary token lookup
         with frozen full-T KV cache reuse across loops
       - Strictly causal per-token adaptive depth routing (`0..4` loops) driven
         by normalized state, relative delta, AND DeltaNet surprise
  5. Core Exit: `out_proj` (768 -> 576) + Prelude residual skip
  6. Coda: 4x Causal GQA TransformerBlock (d=576) + Final RMSNorm + Tied LM Head
  7. Optional JEPA-Style EMA Latent Predictive Aux Loss (`L_JEPA`, train-only,
     zero inference cost)

Composite Objective:
  L_total = L_NTP + lambda_budget * L_budget + lambda_jepa * L_JEPA + lambda_stp * L_STP
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt

from losses.chunked_ce import fused_linear_cross_entropy
from losses.jepa_loss import JEPALatentAuxiliary
from losses.stp_loss import geodesic_stp_loss, loop_trajectory_stp_loss
from models.components import (
    ModelOutput,
    RMSNorm,
    RotaryEmbedding,
    TransformerBlock,
    init_llama_weights,
)
from models.gated_deltanet import GatedDeltaNetBlock
from models.looped_engine import RecurrentGate
from models.mor_looped import (
    EntryDepthRouter,
    InputAnchorGate,
    _dense_block_with_kv,
    _gather_rope,
    _gather_seq,
    _pack_active_indices,
    _scatter_seq,
    _sparse_block_init_kv,
    _sparse_block_reuse_kv,
)


@dataclasses.dataclass
class DeltaMoRConfig:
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

    # Prelude & Coda (pure Causal GQA for sharp syntax & verbatim recall)
    n_prelude_layers: int = 4
    n_coda_layers: int = 4
    use_prelude_residual: bool = True

    # Hybrid 2:1 Input-Anchored Looped Core (12L: 6L + 6H, 8 DeltaNet + 4 GQA)
    d_core: int = 768
    n_l_layers: int = 6
    n_h_layers: int = 6
    core_n_heads: int = 12
    core_n_kv_heads: int = 4
    core_head_dim: int = 64
    core_intermediate_size: int = 1792  # Tuned for ~134.87M exact param parity
    gqa_every_n: int = 3                # [DeltaNet, DeltaNet, GQA] repeating 2:1
    deltanet_conv_kernel: int = 4
    deltanet_chunk_size: int = 128
    n_micro_steps: int = 1
    use_input_anchor: bool = True
    anchor_init_bias: float = -2.0
    gate_init_bias: float = -2.0

    # Strictly Causal Surprise-Driven Adaptive Depth Routing (0..K_max loops)
    max_loops: int = 4
    fixed_loops: int = 0
    use_routing: bool = True
    use_surprise_routing: bool = True
    router_threshold: float = 0.5
    router0_init_bias: float = 0.35
    routerk_init_bias: float = -0.25
    target_avg_loops: float = 1.05
    target_entry_rate: float = 0.60
    max_grad_loops: int = 4

    # Composite Objective: L_NTP + L_budget + L_JEPA + L_STP
    use_jepa_aux: bool = True
    lambda_jepa: float = 0.02
    jepa_predictor_hidden: int = 384
    jepa_horizons: Tuple[int, ...] = (1, 4)
    jepa_ema_decay: float = 0.996

    use_stp: bool = True
    lambda_stp: float = 0.01
    stp_strides: Tuple[int, ...] = (1,)
    stp_loop_weight: float = 0.5
    lambda_budget: float = 0.05

    # Memory / kernel controls
    gradient_checkpointing: bool = False
    ce_chunk_size: int = 512

    @classmethod
    def from_dict(cls, cfg: dict) -> "DeltaMoRConfig":
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in cfg.items() if k in valid_fields}
        if "stp_strides" in filtered and isinstance(filtered["stp_strides"], list):
            filtered["stp_strides"] = tuple(int(s) for s in filtered["stp_strides"])
        if "jepa_horizons" in filtered and isinstance(filtered["jepa_horizons"], list):
            filtered["jepa_horizons"] = tuple(int(h) for h in filtered["jepa_horizons"])
        return cls(**filtered)


class SurpriseContinueRouter(nn.Module):
    """Per-token Continue Router inspecting `[RMSNorm(Z_curr), rel_delta, delta_surprise]`."""

    def __init__(
        self, dim: int, init_bias: float = -0.25, eps: float = 1e-6
    ) -> None:
        super().__init__()
        self.eps = float(eps)
        self.norm = RMSNorm(dim, eps=eps)
        self.head = nn.Linear(dim + 2, 1, bias=True)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.head.bias, float(init_bias))

    def forward(
        self,
        z_curr: torch.Tensor,
        z_prev: torch.Tensor,
        delta_surprise: torch.Tensor,
    ) -> torch.Tensor:
        """Return continue probability `p_cont` in `(0, 1)` of shape `(B, N)`."""
        z_normed = self.norm(z_curr).float()
        delta = (z_curr - z_prev).float()
        delta_rms = torch.sqrt(delta.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        prev_rms = torch.sqrt(z_prev.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        rel_delta = (delta_rms / prev_rms.clamp_min(1e-3)).clamp(0.0, 10.0)
        surp = delta_surprise.float().unsqueeze(-1).clamp(0.0, 10.0)
        feats = torch.cat([z_normed, rel_delta, surp], dim=-1).to(self.head.weight.dtype)
        logits = self.head(feats).squeeze(-1)
        return torch.sigmoid(logits.float())


def _sparse_deltanet_block_full(
    block: GatedDeltaNetBlock,
    x_all: torch.Tensor,
    active_pos: torch.Tensor,
    scatter_pos: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Loop-1 sparse DeltaNet: scans full T context into working memory, MLP on active only."""
    delta_out, surp = block.deltanet(block.input_layernorm(x_all))
    x_act = _gather_seq(x_all, active_pos)
    d_act = _gather_seq(delta_out, active_pos)
    x_act = x_act + d_act
    x_act = x_act + block.mlp(block.post_attention_layernorm(x_act))
    x_all_next = _scatter_seq(x_all, scatter_pos, x_act)
    surp_act = torch.gather(surp, dim=1, index=active_pos)
    return x_all_next, surp_act


def _sparse_deltanet_block_active_only(
    block: GatedDeltaNetBlock,
    x_act: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Loops k>=2 sparse DeltaNet: scans ONLY the N_act hard tokens in ascending order.

    Interleaved GQA layers still attend to all T tokens via frozen KV cache, while
    DeltaNet scales O(N_act) instead of O(T) on deep loops (4x-16x faster, 100% causal).
    """
    return block(x_act)


class DeltaMoRModel(nn.Module):
    """Hybrid Gated-DeltaNet + Attention Input-Anchored Looped Model (`Delta-MoR`)."""

    supports_force_loops: bool = True

    def __init__(self, config: DeltaMoRConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)

        self.token_rotary_emb = RotaryEmbedding(
            head_dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )
        self.core_rotary_emb = RotaryEmbedding(
            head_dim=config.core_head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )

        # Prelude (4L GQA, d=576)
        self.prelude_layers = nn.ModuleList(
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
                for _ in range(config.n_prelude_layers)
            ]
        )
        self.prelude_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        # Core projections & routers
        self.in_proj = nn.Linear(config.d_model, config.d_core, bias=False)
        self.out_proj = nn.Linear(config.d_core, config.d_model, bias=False)

        self.router0 = EntryDepthRouter(
            dim=config.d_core,
            init_bias=config.router0_init_bias,
            eps=config.rms_norm_eps,
        )
        self.router_k = SurpriseContinueRouter(
            dim=config.d_core,
            init_bias=config.routerk_init_bias,
            eps=1e-6,
        )
        self.anchor_gate = InputAnchorGate(
            dim=config.d_core,
            init_bias=config.anchor_init_bias,
            eps=config.rms_norm_eps,
        )

        self.core_norm_l = RMSNorm(config.d_core, eps=config.rms_norm_eps)
        self.core_norm_h = RMSNorm(config.d_core, eps=config.rms_norm_eps)
        self.l_out_norm = RMSNorm(config.d_core, eps=config.rms_norm_eps)
        self.h_out_norm = RMSNorm(config.d_core, eps=config.rms_norm_eps)
        self.gate_norm_l = RMSNorm(config.d_core, eps=config.rms_norm_eps)
        self.gate_norm_h = RMSNorm(config.d_core, eps=config.rms_norm_eps)
        self.core_out_norm = RMSNorm(config.d_core, eps=config.rms_norm_eps)

        # Hybrid 2:1 Core: [DeltaNet, DeltaNet, GQA] repeating across L and H stacks
        def _make_hybrid_stack(n_layers: int) -> nn.ModuleList:
            blocks: List[nn.Module] = []
            every_n = max(1, int(config.gqa_every_n))
            for i in range(n_layers):
                is_gqa = ((i + 1) % every_n) == 0
                if is_gqa:
                    blocks.append(
                        TransformerBlock(
                            d_model=config.d_core,
                            n_heads=config.core_n_heads,
                            n_kv_heads=config.core_n_kv_heads,
                            intermediate_size=config.core_intermediate_size,
                            head_dim=config.core_head_dim,
                            rms_norm_eps=config.rms_norm_eps,
                            dropout=config.dropout,
                        )
                    )
                else:
                    blocks.append(
                        GatedDeltaNetBlock(
                            d_model=config.d_core,
                            n_heads=config.core_n_heads,
                            head_dim=config.core_head_dim,
                            intermediate_size=config.core_intermediate_size,
                            conv_kernel_size=config.deltanet_conv_kernel,
                            chunk_size=config.deltanet_chunk_size,
                            rms_norm_eps=config.rms_norm_eps,
                        )
                    )
            return nn.ModuleList(blocks)

        self.l_layers = _make_hybrid_stack(config.n_l_layers)
        self.h_layers = _make_hybrid_stack(config.n_h_layers)

        self.gate_l = RecurrentGate(config.d_core, init_bias=config.gate_init_bias)
        self.gate_h = RecurrentGate(config.d_core, init_bias=config.gate_init_bias)

        # Coda (4L GQA, d=576) + Final Norm + Tied LM Head
        self.coda_layers = nn.ModuleList(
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
                for _ in range(config.n_coda_layers)
            ]
        )
        self.final_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Train-only JEPA EMA latent auxiliary (discarded at inference)
        if config.use_jepa_aux:
            self.jepa_aux: Optional[JEPALatentAuxiliary] = JEPALatentAuxiliary(
                d_core=config.d_core,
                d_target=config.d_model,
                predictor_hidden=config.jepa_predictor_hidden,
                horizons=config.jepa_horizons,
                ema_decay=config.jepa_ema_decay,
            )
        else:
            self.jepa_aux = None

        total_depth = (
            config.n_prelude_layers
            + config.n_l_layers
            + config.n_h_layers
            + config.n_coda_layers
        )
        init_llama_weights(
            self,
            initializer_range=config.initializer_range,
            n_residual_layers=total_depth,
        )
        # Re-apply specialized initializations after generic Llama init
        nn.init.normal_(self.anchor_gate.proj.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.anchor_gate.proj.bias, float(config.anchor_init_bias))
        nn.init.normal_(self.gate_l.proj.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.gate_l.proj.bias, float(config.gate_init_bias))
        nn.init.normal_(self.gate_h.proj.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.gate_h.proj.bias, float(config.gate_init_bias))
        nn.init.normal_(self.router0.head.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.router0.head.bias, float(config.router0_init_bias))
        nn.init.normal_(self.router_k.head.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.router_k.head.bias, float(config.routerk_init_bias))

        for layer in list(self.l_layers) + list(self.h_layers):
            if isinstance(layer, GatedDeltaNetBlock):
                layer.deltanet.reset_gate_biases()

        if self.jepa_aux is not None:
            self.jepa_aux.sync_from_online(self.out_proj)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    @torch.no_grad()
    def update_ema(self) -> None:
        """Update train-only JEPA EMA target projection after each optimizer step."""
        if self.jepa_aux is not None:
            self.jepa_aux.update_ema(self.out_proj)

    def count_parameters(
        self, trainable_only: bool = False, include_train_only: bool = False
    ) -> int:
        """Return unique parameter count (inference params by default; train-only JEPA excluded)."""
        seen = set()
        total = 0
        for name, p in self.named_parameters():
            if not include_train_only and name.startswith("jepa_aux."):
                continue
            if trainable_only and not p.requires_grad:
                continue
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                total += p.numel()
        return total

    def _run_token_stack(
        self,
        layers: nn.ModuleList,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        use_ckpt = (
            self.config.gradient_checkpointing
            and self.training
            and torch.is_grad_enabled()
        )
        for layer in layers:
            if use_ckpt:
                x = ckpt.checkpoint(layer, x, cos, sin, use_reentrant=False)
            else:
                x = layer(x, cos=cos, sin=sin)
        return x

    def _run_hybrid_stack_dense(
        self,
        layers: nn.ModuleList,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_caches: List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        use_ckpt = (
            self.config.gradient_checkpointing
            and self.training
            and torch.is_grad_enabled()
        )
        surprises: List[torch.Tensor] = []
        for idx, layer in enumerate(layers):
            if isinstance(layer, GatedDeltaNetBlock):
                if use_ckpt:
                    x, surp = ckpt.checkpoint(layer, x, use_reentrant=False)
                else:
                    x, surp = layer(x)
                surprises.append(surp)
            else:
                assert isinstance(layer, TransformerBlock)
                if use_ckpt:
                    x, k, v = ckpt.checkpoint(
                        _dense_block_with_kv, layer, x, cos, sin, use_reentrant=False
                    )
                else:
                    x, k, v = _dense_block_with_kv(layer, x, cos, sin)
                kv_caches[idx] = (k, v)
        return x, surprises

    def _run_hybrid_stack_sparse(
        self,
        layers: nn.ModuleList,
        x_all: torch.Tensor,
        active_pos: torch.Tensor,
        scatter_pos: torch.Tensor,
        cos_all: torch.Tensor,
        sin_all: torch.Tensor,
        cos_act: torch.Tensor,
        sin_act: torch.Tensor,
        causal_mask: torch.Tensor,
        kv_caches: List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
        is_first_loop: bool,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        use_ckpt = (
            self.config.gradient_checkpointing
            and self.training
            and torch.is_grad_enabled()
        )
        surprises: List[torch.Tensor] = []
        if is_first_loop:
            for idx, layer in enumerate(layers):
                if isinstance(layer, GatedDeltaNetBlock):
                    if use_ckpt:
                        x_all, surp_act = ckpt.checkpoint(
                            _sparse_deltanet_block_full,
                            layer,
                            x_all,
                            active_pos,
                            scatter_pos,
                            use_reentrant=False,
                        )
                    else:
                        x_all, surp_act = _sparse_deltanet_block_full(
                            layer, x_all, active_pos, scatter_pos
                        )
                    surprises.append(surp_act)
                else:
                    assert isinstance(layer, TransformerBlock)
                    if use_ckpt:
                        x_all, k, v = ckpt.checkpoint(
                            _sparse_block_init_kv,
                            layer,
                            x_all,
                            active_pos,
                            scatter_pos,
                            cos_all,
                            sin_all,
                            cos_act,
                            sin_act,
                            causal_mask,
                            use_reentrant=False,
                        )
                    else:
                        x_all, k, v = _sparse_block_init_kv(
                            layer,
                            x_all,
                            active_pos,
                            scatter_pos,
                            cos_all,
                            sin_all,
                            cos_act,
                            sin_act,
                            causal_mask,
                        )
                    kv_caches[idx] = (k, v)
            return _gather_seq(x_all, active_pos), surprises

        # Loops k >= 2: carry ONLY x_act (B, N_act, D) through DeltaNet & GQA (reusing full-T KV!)
        x_act = _gather_seq(x_all, active_pos)
        for idx, layer in enumerate(layers):
            if isinstance(layer, GatedDeltaNetBlock):
                if use_ckpt:
                    x_act, surp_act = ckpt.checkpoint(
                        _sparse_deltanet_block_active_only,
                        layer,
                        x_act,
                        use_reentrant=False,
                    )
                else:
                    x_act, surp_act = _sparse_deltanet_block_active_only(layer, x_act)
                surprises.append(surp_act)
            else:
                assert isinstance(layer, TransformerBlock)
                cache = kv_caches[idx]
                assert cache is not None, "GQA KV cache must be initialized in loop 1"
                k_cache, v_cache = cache
                if use_ckpt:
                    x_act, k_new, v_new = ckpt.checkpoint(
                        _sparse_block_reuse_kv,
                        layer,
                        x_act,
                        k_cache,
                        v_cache,
                        scatter_pos,
                        cos_act,
                        sin_act,
                        causal_mask,
                        use_reentrant=False,
                    )
                else:
                    x_act, k_new, v_new = _sparse_block_reuse_kv(
                        layer,
                        x_act,
                        k_cache,
                        v_cache,
                        scatter_pos,
                        cos_act,
                        sin_act,
                        causal_mask,
                    )
                kv_caches[idx] = (k_new, v_new)
        return x_act, surprises

    def _single_core_loop_dense(
        self,
        z_h: torch.Tensor,
        z_l: torch.Tensor,
        x0: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        l_kv_caches: List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
        h_kv_caches: List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_tilde = self.anchor_gate(z_h, x0) if self.config.use_input_anchor else z_h
        all_surps: List[torch.Tensor] = []

        for _ in range(self.config.n_micro_steps):
            l_in = self.core_norm_l(z_l + z_tilde)
            l_out, l_surps = self._run_hybrid_stack_dense(
                self.l_layers, l_in, cos, sin, l_kv_caches
            )
            all_surps.extend(l_surps)
            l_out = self.l_out_norm(l_out)
            z_l = z_l + self.gate_l(self.gate_norm_l(z_l)).to(l_out.dtype) * l_out

        h_in = self.core_norm_h(z_tilde + z_l)
        h_out, h_surps = self._run_hybrid_stack_dense(
            self.h_layers, h_in, cos, sin, h_kv_caches
        )
        all_surps.extend(h_surps)
        h_out = self.h_out_norm(h_out)
        z_h_cand = z_tilde + self.gate_h(self.gate_norm_h(z_tilde)).to(h_out.dtype) * h_out

        if all_surps:
            mean_surp = torch.stack(all_surps, dim=0).mean(dim=0)  # (B, T)
        else:
            mean_surp = torch.zeros(z_h.shape[:2], device=z_h.device, dtype=torch.float32)
        return z_h_cand, z_l, mean_surp

    def _single_core_loop_sparse(
        self,
        z_h_all: torch.Tensor,
        z_l_all: torch.Tensor,
        x0_all: torch.Tensor,
        active_pos: torch.Tensor,
        scatter_pos: torch.Tensor,
        cos_all: torch.Tensor,
        sin_all: torch.Tensor,
        l_kv_caches: List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
        h_kv_caches: List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t = z_h_all.shape[1]
        device = z_h_all.device
        cos_act, sin_act = _gather_rope(cos_all, sin_all, active_pos)
        pos_k = torch.arange(t, device=device, dtype=torch.long)
        causal_mask = (pos_k.view(1, 1, t) <= active_pos.unsqueeze(-1)).unsqueeze(1)

        z_h_act = _gather_seq(z_h_all, active_pos)
        z_l_act = _gather_seq(z_l_all, active_pos)
        x0_act = _gather_seq(x0_all, active_pos)

        z_tilde_act = (
            self.anchor_gate(z_h_act, x0_act)
            if self.config.use_input_anchor
            else z_h_act
        )
        is_first_loop = not any(c is not None for c in l_kv_caches)
        z_tilde_all = _scatter_seq(z_h_all, scatter_pos, z_tilde_act) if is_first_loop else z_h_all
        all_surps: List[torch.Tensor] = []

        # Micro L-Module
        z_l_all_curr = z_l_all
        for _ in range(self.config.n_micro_steps):
            if is_first_loop:
                l_in_all = self.core_norm_l(z_l_all_curr + z_tilde_all)
            else:
                l_in_act = self.core_norm_l(z_l_act + z_tilde_act)
                l_in_all = _scatter_seq(z_l_all_curr, scatter_pos, l_in_act)
            l_out_act, l_surps = self._run_hybrid_stack_sparse(
                self.l_layers,
                l_in_all,
                active_pos,
                scatter_pos,
                cos_all,
                sin_all,
                cos_act,
                sin_act,
                causal_mask,
                l_kv_caches,
                is_first_loop=is_first_loop,
            )
            all_surps.extend(l_surps)
            l_out_act = self.l_out_norm(l_out_act)
            z_l_act = (
                z_l_act
                + self.gate_l(self.gate_norm_l(z_l_act)).to(l_out_act.dtype) * l_out_act
            )
            if is_first_loop:
                z_l_all_curr = _scatter_seq(z_l_all_curr, scatter_pos, z_l_act)

        # Macro H-Module
        if is_first_loop:
            h_in_all = self.core_norm_h(z_tilde_all + z_l_all_curr)
        else:
            h_in_act = self.core_norm_h(z_tilde_act + z_l_act)
            h_in_all = _scatter_seq(z_h_all, scatter_pos, h_in_act)
        h_out_act, h_surps = self._run_hybrid_stack_sparse(
            self.h_layers,
            h_in_all,
            active_pos,
            scatter_pos,
            cos_all,
            sin_all,
            cos_act,
            sin_act,
            causal_mask,
            h_kv_caches,
            is_first_loop=is_first_loop,
        )
        all_surps.extend(h_surps)
        h_out_act = self.h_out_norm(h_out_act)
        z_h_cand_act = (
            z_tilde_act
            + self.gate_h(self.gate_norm_h(z_tilde_act)).to(h_out_act.dtype) * h_out_act
        )

        if all_surps:
            surp_act = torch.stack(all_surps, dim=0).mean(dim=0)  # (B, N_act)
        else:
            surp_act = torch.zeros(
                active_pos.shape, device=device, dtype=torch.float32
            )
        return z_h_cand_act, z_l_act, surp_act

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_logits: bool = False,
        return_hidden_states: bool = False,
        force_loops: Optional[int] = None,
    ) -> ModelOutput:
        b, seq_len = input_ids.shape
        device = input_ids.device

        # 1. Embeddings + Prelude (4L GQA, d=576)
        x = self.embed_tokens(input_ids)
        tok_cos, tok_sin = self.token_rotary_emb(seq_len, device=device, dtype=x.dtype)
        h_prelude = self._run_token_stack(self.prelude_layers, x, tok_cos, tok_sin)
        h_prelude_normed = self.prelude_norm(h_prelude)

        # 2. Core Entry Projection -> Immutable Anchor X_0 (B, T, d_core)
        x0 = self.in_proj(h_prelude_normed)
        core_cos, core_sin = self.core_rotary_emb(seq_len, device=device, dtype=x0.dtype)

        if force_loops is not None:
            adaptive = False
            k_target = max(0, int(force_loops))
        elif not self.config.use_routing or self.config.fixed_loops > 0:
            adaptive = False
            k_target = (
                max(0, int(self.config.fixed_loops))
                if self.config.fixed_loops > 0
                else int(self.config.max_loops)
            )
        else:
            adaptive = True
            k_target = int(self.config.max_loops)

        z_h = x0
        z_l = x0
        loop_states: List[torch.Tensor] = [x0]
        l_kv_caches: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [
            None
        ] * len(self.l_layers)
        h_kv_caches: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [
            None
        ] * len(self.h_layers)

        loops_executed = 0
        executed_loops_per_tok = torch.zeros((b, seq_len), device=device, dtype=torch.float32)
        surprise_vals: List[float] = []

        if not adaptive:
            for k in range(1, k_target + 1):
                detach_loop = (
                    self.training
                    and torch.is_grad_enabled()
                    and k > self.config.max_grad_loops
                )
                if detach_loop:
                    amp_active = torch.is_autocast_enabled(device.type)
                    amp_dtype = (
                        torch.get_autocast_dtype(device.type)
                        if amp_active
                        else x0.dtype
                    )
                    with (
                        torch.no_grad(),
                        torch.amp.autocast(
                            device_type=device.type,
                            dtype=amp_dtype,
                            enabled=amp_active,
                            cache_enabled=False,
                        ),
                    ):
                        z_h, z_l, surp_k = self._single_core_loop_dense(
                            z_h, z_l, x0, core_cos, core_sin, l_kv_caches, h_kv_caches
                        )
                else:
                    z_h, z_l, surp_k = self._single_core_loop_dense(
                        z_h, z_l, x0, core_cos, core_sin, l_kv_caches, h_kv_caches
                    )
                loops_executed = k
                executed_loops_per_tok = executed_loops_per_tok + 1.0
                surprise_vals.append(float(surp_k.detach().mean().item()))
                loop_states.append(z_h)

            expected_loops = executed_loops_per_tok
            mean_entry_prob = torch.tensor(
                1.0 if k_target > 0 else 0.0, device=device, dtype=torch.float32
            )
            frac_zero_loops = 1.0 if k_target == 0 else 0.0
            frac_deep_loops = 1.0 if k_target >= 2 else 0.0
        else:
            thresh = float(self.config.router_threshold)
            p_enter = self.router0(x0)
            mean_entry_prob = p_enter.mean()

            rem_prob = p_enter
            expected_loops = rem_prob
            active_mask = p_enter >= thresh
            step_gate_all = p_enter

            frac_zero_loops = float((~active_mask).float().mean().item())
            frac_deep_loops = 0.0

            for k in range(1, k_target + 1):
                n_max, active_pos, scatter_pos, valid_q = _pack_active_indices(active_mask)
                if n_max == 0:
                    break

                loops_executed = k
                if k == 2:
                    frac_deep_loops = float(active_mask.float().mean().item())
                executed_loops_per_tok = executed_loops_per_tok + active_mask.float()

                detach_loop = (
                    self.training
                    and torch.is_grad_enabled()
                    and k > self.config.max_grad_loops
                )

                z_h_prev = z_h
                if active_pos is None:
                    if detach_loop:
                        amp_active = torch.is_autocast_enabled(device.type)
                        amp_dtype = (
                            torch.get_autocast_dtype(device.type)
                            if amp_active
                            else x0.dtype
                        )
                        with (
                            torch.no_grad(),
                            torch.amp.autocast(
                                device_type=device.type,
                                dtype=amp_dtype,
                                enabled=amp_active,
                                cache_enabled=False,
                            ),
                        ):
                            z_h_cand, z_l_cand, surp_k = self._single_core_loop_dense(
                                z_h, z_l, x0, core_cos, core_sin, l_kv_caches, h_kv_caches
                            )
                    else:
                        z_h_cand, z_l_cand, surp_k = self._single_core_loop_dense(
                            z_h, z_l, x0, core_cos, core_sin, l_kv_caches, h_kv_caches
                        )
                    g = step_gate_all.to(z_h.dtype).unsqueeze(-1)
                    z_h = z_h + g * (z_h_cand - z_h)
                    z_l = z_l + g * (z_l_cand - z_l)
                    surprise_vals.append(float(surp_k.detach().mean().item()))
                else:
                    assert scatter_pos is not None and valid_q is not None
                    if detach_loop:
                        amp_active = torch.is_autocast_enabled(device.type)
                        amp_dtype = (
                            torch.get_autocast_dtype(device.type)
                            if amp_active
                            else x0.dtype
                        )
                        with (
                            torch.no_grad(),
                            torch.amp.autocast(
                                device_type=device.type,
                                dtype=amp_dtype,
                                enabled=amp_active,
                                cache_enabled=False,
                            ),
                        ):
                            z_h_cand_act, z_l_cand_act, surp_act = (
                                self._single_core_loop_sparse(
                                    z_h,
                                    z_l,
                                    x0,
                                    active_pos,
                                    scatter_pos,
                                    core_cos,
                                    core_sin,
                                    l_kv_caches,
                                    h_kv_caches,
                                )
                            )
                    else:
                        z_h_cand_act, z_l_cand_act, surp_act = (
                            self._single_core_loop_sparse(
                                z_h,
                                z_l,
                                x0,
                                active_pos,
                                scatter_pos,
                                core_cos,
                                core_sin,
                                l_kv_caches,
                                h_kv_caches,
                            )
                        )
                    z_h_act_old = _gather_seq(z_h, active_pos)
                    z_l_act_old = _gather_seq(z_l, active_pos)
                    g_act = torch.gather(step_gate_all, dim=1, index=active_pos)
                    g_act = g_act.to(z_h.dtype).unsqueeze(-1)
                    z_h_act_new = z_h_act_old + g_act * (z_h_cand_act - z_h_act_old)
                    z_l_act_new = z_l_act_old + g_act * (z_l_cand_act - z_l_act_old)
                    z_h = _scatter_seq(z_h, scatter_pos, z_h_act_new)
                    z_l = _scatter_seq(z_l, scatter_pos, z_l_act_new)

                    valid_f = valid_q.float()
                    surp_mean = (
                        (surp_act.detach() * valid_f).sum()
                        / valid_f.sum().clamp_min(1.0)
                    ).item()
                    surprise_vals.append(float(surp_mean))

                loop_states.append(z_h)

                if k < k_target:
                    if active_pos is None:
                        surp_in = (
                            surp_k
                            if self.config.use_surprise_routing
                            else torch.zeros_like(surp_k)
                        )
                        p_cont_all = self.router_k(z_h, z_h_prev, surp_in)
                    else:
                        assert scatter_pos is not None and valid_q is not None
                        z_h_curr_act = _gather_seq(z_h, active_pos)
                        z_h_prev_act = _gather_seq(z_h_prev, active_pos)
                        surp_in = (
                            surp_act
                            if self.config.use_surprise_routing
                            else torch.zeros_like(surp_act)
                        )
                        p_cont_act = self.router_k(z_h_curr_act, z_h_prev_act, surp_in)
                        p_cont_act = p_cont_act * valid_q.float()
                        p_buf = torch.zeros(
                            (b, seq_len + 1), device=device, dtype=torch.float32
                        )
                        p_buf = p_buf.scatter(dim=1, index=scatter_pos, src=p_cont_act)
                        p_cont_all = p_buf[:, :seq_len]

                    rem_prob = rem_prob * p_cont_all
                    expected_loops = expected_loops + rem_prob
                    active_mask = active_mask & (p_cont_all >= thresh)
                    step_gate_all = p_cont_all

        # 3. Core Exit + Prelude Residual + Coda (4L GQA, d=576)
        z_core_normed = self.core_out_norm(z_h)
        z_core_out = self.out_proj(z_core_normed)
        h_coda = (h_prelude + z_core_out) if self.config.use_prelude_residual else z_core_out
        h_coda = self._run_token_stack(self.coda_layers, h_coda, tok_cos, tok_sin)
        final_hidden = self.final_norm(h_coda)

        # 4. Composite Objective & Diagnostics
        aux_losses: Dict[str, torch.Tensor] = {}
        metrics: Dict[str, float] = {
            "avg_loops": float(executed_loops_per_tok.mean().item()),
            "expected_loops": float(expected_loops.detach().mean().item()),
            "frac_zero_loops": float(frac_zero_loops),
            "frac_deep_loops": float(frac_deep_loops),
            "loops_executed": float(loops_executed),
            "delta_surprise": (
                sum(surprise_vals) / len(surprise_vals) if surprise_vals else 0.0
            ),
        }

        # L_STP
        stp_detach = (not self.config.use_stp) or (self.config.lambda_stp == 0.0)
        stp_token = geodesic_stp_loss(
            final_hidden,
            strides=self.config.stp_strides,
            detach=stp_detach,
        )
        if (
            self.config.use_stp
            and self.config.stp_loop_weight > 0.0
            and len(loop_states) >= 3
        ):
            stp_loop = loop_trajectory_stp_loss(loop_states)
            stp_loss = stp_token + self.config.stp_loop_weight * stp_loop
        else:
            stp_loss = stp_token
        metrics["stp_loss"] = float(stp_loss.detach().item())

        # L_budget
        if adaptive and self.config.lambda_budget > 0.0:
            budget_loss = (
                expected_loops.mean() - float(self.config.target_avg_loops)
            ).pow(2)
            if self.config.target_entry_rate > 0.0:
                entry_loss = (
                    mean_entry_prob - float(self.config.target_entry_rate)
                ).pow(2)
                budget_loss = budget_loss + entry_loss
        else:
            budget_loss = torch.zeros((), device=device, dtype=torch.float32)
        aux_losses["budget_loss"] = budget_loss
        metrics["budget_loss"] = float(budget_loss.detach().item())

        # L_JEPA (train-only; zero cost at eval/inference)
        if (
            self.training
            and targets is not None
            and self.jepa_aux is not None
            and self.config.use_jepa_aux
            and self.config.lambda_jepa > 0.0
        ):
            jepa_loss = self.jepa_aux(z_core_normed)
            aux_losses["jepa_loss"] = jepa_loss
            metrics["jepa_loss"] = float(jepa_loss.detach().item())
        else:
            jepa_loss = torch.zeros((), device=device, dtype=torch.float32)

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
            if adaptive and self.config.lambda_budget > 0.0:
                total_loss = total_loss + self.config.lambda_budget * budget_loss
            if (
                self.training
                and self.jepa_aux is not None
                and self.config.use_jepa_aux
                and self.config.lambda_jepa > 0.0
            ):
                total_loss = total_loss + self.config.lambda_jepa * jepa_loss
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
