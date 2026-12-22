"""Architecture 1: Input-Anchored Adaptive Looped Transformer (`MoR-Looped`).

Implements Section 2 of `proposed_architectures.md` (~135M unique params, ~1.0x
FLOP-matched to SmolLM2-135M at target_avg_loops ≈ 1.05):

  1. Tied Token Embeddings (49,152 x 576)
  2. Prelude: 4x Llama TransformerBlock (d=576, 9Q/3KV, hd=64, SwiGLU 1536) + RMSNorm
  3. Core Entry Projection: `in_proj` (576 -> 768) producing immutable Anchor `X_0`
  4. Strictly Causal Token-Level Depth Router (`router0` for 0 vs >=1 loops,
     `routerK` inspecting normalized state + relative delta for loops 2..K_max)
  5. Shared Input-Anchored Looped Core (12 layers: 6 Micro L + 6 Macro H, d=768,
     12Q/4KV, hd=64, SwiGLU 2048):
       - Per-loop Input-Anchor Re-Injection:
           alpha_k = sigmoid(W_a * RMSNorm([Z_H^(k-1), X_0]) + b_a)
           Z_tilde = Z_H^(k-1) + alpha_k * X_0
       - Bounded unit-RMS updates (`l_out_norm`, `h_out_norm`) + zero-init gates
       - Sparse active-token execution with frozen full-T KV cache reuse across
         loops (strictly causal per-token routing; zero future-token leakage)
  6. Core Exit: `out_proj` (768 -> 576) + Prelude residual skip
  7. Coda: 4x Llama TransformerBlock (d=576, 9Q/3KV, hd=64, SwiGLU 1536) + Final RMSNorm
  8. Tied LM Head + Chunked Linear Cross-Entropy (`L_NTP`)

Composite 3-loss objective:
  L_total = L_NTP + lambda_budget * L_budget + lambda_stp * L_STP
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt

from losses.chunked_ce import fused_linear_cross_entropy
from losses.stp_loss import geodesic_stp_loss, loop_trajectory_stp_loss
from models.components import (
    ModelOutput,
    RMSNorm,
    RotaryEmbedding,
    TransformerBlock,
    apply_rotary_pos_emb,
    init_llama_weights,
    repeat_kv,
)
from models.looped_engine import RecurrentGate


@dataclasses.dataclass
class MoRLoopedConfig:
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

    # Prelude & Coda
    n_prelude_layers: int = 4
    n_coda_layers: int = 4
    use_prelude_residual: bool = True

    # Shared Input-Anchored Looped Core (12L: 6L + 6H at d_core=768)
    d_core: int = 768
    n_l_layers: int = 6
    n_h_layers: int = 6
    core_n_heads: int = 12
    core_n_kv_heads: int = 4
    core_head_dim: int = 64
    core_intermediate_size: int = 2048
    n_micro_steps: int = 1
    use_input_anchor: bool = True
    anchor_init_bias: float = -2.0
    gate_init_bias: float = -2.0

    # Strictly Causal Token-Level Adaptive Depth Routing (MoR, 0..K_max loops)
    max_loops: int = 4
    fixed_loops: int = 0          # >0 overrides adaptive routing with fixed k loops
    use_routing: bool = True      # False disables adaptive routing (runs fixed/max loops)
    router_threshold: float = 0.5
    router0_init_bias: float = 0.35    # sigmoid(0.35) ≈ 0.59 (~30% 0-loop fast path at init)
    routerk_init_bias: float = -0.25   # sigmoid(-0.25) ≈ 0.44 (~1.05 expected loops)
    target_avg_loops: float = 1.05
    target_entry_rate: float = 0.60    # <=0 disables entry-rate stabilizer
    max_grad_loops: int = 4            # Full BPTT across all loops (sparse loops 3-4 are tiny)

    # Composite 3-loss objective weights
    use_stp: bool = True
    lambda_stp: float = 0.015
    stp_strides: Tuple[int, ...] = (1,)
    stp_loop_weight: float = 0.5
    lambda_budget: float = 0.05

    # Memory / kernel controls
    gradient_checkpointing: bool = False
    ce_chunk_size: int = 512

    @classmethod
    def from_dict(cls, cfg: dict) -> "MoRLoopedConfig":
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in cfg.items() if k in valid_fields}
        if "stp_strides" in filtered and isinstance(filtered["stp_strides"], list):
            filtered["stp_strides"] = tuple(int(s) for s in filtered["stp_strides"])
        return cls(**filtered)


class InputAnchorGate(nn.Module):
    """Per-loop Input-Anchor Re-Injection gate (Section 2 Eq. 1).

    alpha_k = sigmoid(W_a * RMSNorm([Z_H^(k-1), X_0]) + b_a)
    Z_tilde = Z_H^(k-1) + alpha_k * X_0
    """

    def __init__(
        self, dim: int, init_bias: float = -2.0, eps: float = 1e-5
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.norm = RMSNorm(2 * self.dim, eps=eps)
        self.proj = nn.Linear(2 * self.dim, self.dim, bias=True)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.proj.bias, float(init_bias))

    def forward(self, z_h: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        pair = self.norm(torch.cat([z_h, x0], dim=-1))
        alpha = torch.sigmoid(self.proj(pair)).to(z_h.dtype)
        return z_h + alpha * x0


class EntryDepthRouter(nn.Module):
    """Strictly per-token Entry Router deciding 0 core loops vs >=1 core loops."""

    def __init__(
        self, dim: int, init_bias: float = 0.62, eps: float = 1e-5
    ) -> None:
        super().__init__()
        self.norm = RMSNorm(dim, eps=eps)
        self.head = nn.Linear(dim, 1, bias=True)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.head.bias, float(init_bias))

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        """Return per-token entry probability `p_enter` in (0, 1) of shape `(B, T)`."""
        h = self.norm(x0)
        logits = self.head(h).squeeze(-1)
        return torch.sigmoid(logits.float())


class ContinueDepthRouter(nn.Module):
    """Strictly per-token Continue Router inspecting normalized state & relative delta."""

    def __init__(
        self, dim: int, init_bias: float = -0.35, eps: float = 1e-6
    ) -> None:
        super().__init__()
        self.eps = float(eps)
        self.norm = RMSNorm(dim, eps=eps)
        self.head = nn.Linear(dim + 1, 1, bias=True)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.head.bias, float(init_bias))

    def forward(self, z_curr: torch.Tensor, z_prev: torch.Tensor) -> torch.Tensor:
        """Return per-token continue probability `p_cont` in (0, 1) of shape `(B, N)`."""
        z_normed = self.norm(z_curr).float()
        delta = (z_curr - z_prev).float()
        delta_rms = torch.sqrt(delta.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        prev_rms = torch.sqrt(z_prev.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        rel_delta = (delta_rms / prev_rms.clamp_min(1e-3)).clamp(0.0, 10.0)
        feats = torch.cat([z_normed, rel_delta], dim=-1).to(self.head.weight.dtype)
        logits = self.head(feats).squeeze(-1)
        return torch.sigmoid(logits.float())


def _pack_active_indices(
    active_mask: torch.Tensor,
) -> Tuple[int, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Pack active boolean mask `(B, T)` into sorted per-row indices `(B, N_max)`.

    Returns:
      - n_max: max active count across the batch (0 if none active)
      - active_pos: `(B, n_max)` valid gather positions in `[0, T-1]` (0 for padded slots)
      - scatter_pos: `(B, n_max)` scatter positions (`T` trash slot for padded slots)
      - valid_q: `(B, n_max)` boolean mask of real vs padded active slots
    """
    b, t = active_mask.shape
    device = active_mask.device
    counts = active_mask.sum(dim=1)  # (B,)
    n_max = int(counts.max().item())
    if n_max == 0:
        return 0, None, None, None
    if n_max == t and bool(counts.min().item() == t):
        return t, None, None, None

    ranks = active_mask.long().cumsum(dim=1) - 1  # (B, T)
    slot_idx = torch.where(active_mask, ranks, torch.full_like(ranks, n_max))
    pos_grid = torch.arange(t, device=device, dtype=torch.long).unsqueeze(0).expand(b, -1)

    buf = torch.zeros((b, n_max + 1), device=device, dtype=torch.long)
    buf.scatter_(1, slot_idx, pos_grid)
    active_pos = buf[:, :n_max]  # (B, n_max), strictly sorted ascending
    valid_q = torch.arange(n_max, device=device).unsqueeze(0) < counts.unsqueeze(1)
    scatter_pos = torch.where(valid_q, active_pos, torch.full_like(active_pos, t))
    return n_max, active_pos, scatter_pos, valid_q


def _gather_seq(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Gather `(B, N, D)` from `x` of shape `(B, T, D)` at `pos` `(B, N)`."""
    idx = pos.unsqueeze(-1).expand(-1, -1, x.shape[-1])
    return torch.gather(x, dim=1, index=idx)


def _scatter_seq(
    base: torch.Tensor, scatter_pos: torch.Tensor, values: torch.Tensor
) -> torch.Tensor:
    """Out-of-place scatter `values` `(B, N, D)` into `base` `(B, T, D)` using trash slot `T`."""
    b, t, d = base.shape
    trash = torch.zeros((b, 1, d), device=base.device, dtype=base.dtype)
    buf = torch.cat([base, trash], dim=1)  # (B, T + 1, D)
    idx = scatter_pos.unsqueeze(-1).expand(-1, -1, d)
    out = buf.scatter(dim=1, index=idx, src=values.to(base.dtype))
    return out[:, :t, :]


def _scatter_kv(
    cache: torch.Tensor, scatter_pos: torch.Tensor, values: torch.Tensor
) -> torch.Tensor:
    """Out-of-place scatter `values` `(B, H_kv, N, hd)` into `cache` `(B, H_kv, T, hd)`."""
    b, h_kv, t, hd = cache.shape
    trash = torch.zeros((b, h_kv, 1, hd), device=cache.device, dtype=cache.dtype)
    buf = torch.cat([cache, trash], dim=2)  # (B, H_kv, T + 1, hd)
    idx = scatter_pos[:, None, :, None].expand(b, h_kv, -1, hd)
    out = buf.scatter(dim=2, index=idx, src=values.to(cache.dtype))
    return out[:, :, :t, :]


def _gather_rope(
    cos_all: torch.Tensor, sin_all: torch.Tensor, active_pos: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather RoPE `(1, 1, T, hd)` at `active_pos` `(B, N)` -> `(B, 1, N, hd)`."""
    b, n = active_pos.shape
    hd = cos_all.shape[-1]
    cos_2d = cos_all[0, 0]  # (T, hd)
    sin_2d = sin_all[0, 0]  # (T, hd)
    flat = active_pos.reshape(-1)
    cos_act = cos_2d.index_select(0, flat).view(b, 1, n, hd)
    sin_act = sin_2d.index_select(0, flat).view(b, 1, n, hd)
    return cos_act, sin_act


def _dense_block_with_kv(
    block: TransformerBlock,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run a standard dense causal TransformerBlock while returning its K/V cache."""
    b, t, _ = x.shape
    attn = block.self_attn
    h = block.input_layernorm(x)

    q = attn.q_proj(h).view(b, t, attn.n_heads, attn.head_dim).transpose(1, 2)
    k = attn.k_proj(h).view(b, t, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    v = attn.v_proj(h).view(b, t, attn.n_kv_heads, attn.head_dim).transpose(1, 2)

    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    k_rep = repeat_kv(k, attn.n_rep)
    v_rep = repeat_kv(v, attn.n_rep)

    drop_p = attn.dropout if attn.training else 0.0
    out = F.scaled_dot_product_attention(
        q, k_rep, v_rep, attn_mask=None, dropout_p=drop_p, is_causal=True
    )
    out = out.transpose(1, 2).contiguous().view(b, t, attn.n_heads * attn.head_dim)
    x = x + attn.o_proj(out)
    x = x + block.mlp(block.post_attention_layernorm(x))
    return x, k, v


def _sparse_block_init_kv(
    block: TransformerBlock,
    x_all: torch.Tensor,
    active_pos: torch.Tensor,
    scatter_pos: torch.Tensor,
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
    cos_act: torch.Tensor,
    sin_act: torch.Tensor,
    causal_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Loop-1 sparse block: initializes full-T KV cache, runs Q/O/MLP ONLY on active tokens."""
    b, t, _ = x_all.shape
    n_act = active_pos.shape[1]
    attn = block.self_attn

    # Project full-T K/V once so exited 0-loop tokens have frozen KV entries for all loops
    h_all = block.input_layernorm(x_all)
    k_all = attn.k_proj(h_all).view(b, t, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    v_all = attn.v_proj(h_all).view(b, t, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    # Apply RoPE to K_all (dummy Q slice avoids extra compute)
    _, k_all = apply_rotary_pos_emb(k_all, k_all, cos_all, sin_all)

    # Active-only Q projection, RoPE, SDPA, O projection, and SwiGLU FFN
    x_act = _gather_seq(x_all, active_pos)
    h_act = _gather_seq(h_all, active_pos)
    q_act = attn.q_proj(h_act).view(b, n_act, attn.n_heads, attn.head_dim).transpose(1, 2)
    q_act, _ = apply_rotary_pos_emb(q_act, q_act, cos_act, sin_act)

    k_rep = repeat_kv(k_all, attn.n_rep)
    v_rep = repeat_kv(v_all, attn.n_rep)
    drop_p = attn.dropout if attn.training else 0.0
    attn_out = F.scaled_dot_product_attention(
        q_act, k_rep, v_rep, attn_mask=causal_mask, dropout_p=drop_p, is_causal=False
    )
    attn_out = (
        attn_out.transpose(1, 2)
        .contiguous()
        .view(b, n_act, attn.n_heads * attn.head_dim)
    )
    x_act = x_act + attn.o_proj(attn_out)
    x_act = x_act + block.mlp(block.post_attention_layernorm(x_act))

    # Scatter active outputs back into x_all so subsequent loop-1 layers see updated active states
    x_all_next = _scatter_seq(x_all, scatter_pos, x_act)
    return x_all_next, k_all, v_all


def _sparse_block_reuse_kv(
    block: TransformerBlock,
    x_act: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    scatter_pos: torch.Tensor,
    cos_act: torch.Tensor,
    sin_act: torch.Tensor,
    causal_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Loops k>=2 sparse block: reuses frozen KV for exited tokens, updates ONLY active tokens."""
    b, n_act, _ = x_act.shape
    attn = block.self_attn

    h_act = block.input_layernorm(x_act)
    q_act = attn.q_proj(h_act).view(b, n_act, attn.n_heads, attn.head_dim).transpose(1, 2)
    k_act = attn.k_proj(h_act).view(b, n_act, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    v_act = attn.v_proj(h_act).view(b, n_act, attn.n_kv_heads, attn.head_dim).transpose(1, 2)

    q_act, k_act = apply_rotary_pos_emb(q_act, k_act, cos_act, sin_act)

    # Scatter-update ONLY active positions into the frozen KV cache
    k_all = _scatter_kv(k_cache, scatter_pos, k_act)
    v_all = _scatter_kv(v_cache, scatter_pos, v_act)

    k_rep = repeat_kv(k_all, attn.n_rep)
    v_rep = repeat_kv(v_all, attn.n_rep)
    drop_p = attn.dropout if attn.training else 0.0
    attn_out = F.scaled_dot_product_attention(
        q_act, k_rep, v_rep, attn_mask=causal_mask, dropout_p=drop_p, is_causal=False
    )
    attn_out = (
        attn_out.transpose(1, 2)
        .contiguous()
        .view(b, n_act, attn.n_heads * attn.head_dim)
    )
    x_act = x_act + attn.o_proj(attn_out)
    x_act = x_act + block.mlp(block.post_attention_layernorm(x_act))
    return x_act, k_all, v_all


class MoRLoopedModel(nn.Module):
    """Input-Anchored Adaptive Looped Transformer (`MoR-Looped`, ~135M params)."""

    supports_force_loops: bool = True

    def __init__(self, config: MoRLoopedConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)

        # Token-space RoPE (shared by Prelude and Coda)
        self.token_rotary_emb = RotaryEmbedding(
            head_dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )
        # Core-space RoPE (shared by L-Module and H-Module)
        self.core_rotary_emb = RotaryEmbedding(
            head_dim=config.core_head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )

        # Prelude (4L, d=576)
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

        # Core entry / exit projections
        self.in_proj = nn.Linear(config.d_model, config.d_core, bias=False)
        self.out_proj = nn.Linear(config.d_core, config.d_model, bias=False)

        # Strictly causal per-token adaptive depth routers
        self.router0 = EntryDepthRouter(
            dim=config.d_core,
            init_bias=config.router0_init_bias,
            eps=config.rms_norm_eps,
        )
        self.router_k = ContinueDepthRouter(
            dim=config.d_core,
            init_bias=config.routerk_init_bias,
            eps=1e-6,
        )

        # Per-loop Input-Anchor Re-Injection gate
        self.anchor_gate = InputAnchorGate(
            dim=config.d_core,
            init_bias=config.anchor_init_bias,
            eps=config.rms_norm_eps,
        )

        # Shared Looped Core norms & bounded recurrent gates
        self.core_norm_l = RMSNorm(config.d_core, eps=config.rms_norm_eps)
        self.core_norm_h = RMSNorm(config.d_core, eps=config.rms_norm_eps)
        self.l_out_norm = RMSNorm(config.d_core, eps=config.rms_norm_eps)
        self.h_out_norm = RMSNorm(config.d_core, eps=config.rms_norm_eps)
        self.gate_norm_l = RMSNorm(config.d_core, eps=config.rms_norm_eps)
        self.gate_norm_h = RMSNorm(config.d_core, eps=config.rms_norm_eps)
        self.core_out_norm = RMSNorm(config.d_core, eps=config.rms_norm_eps)

        self.l_layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=config.d_core,
                    n_heads=config.core_n_heads,
                    n_kv_heads=config.core_n_kv_heads,
                    intermediate_size=config.core_intermediate_size,
                    head_dim=config.core_head_dim,
                    rms_norm_eps=config.rms_norm_eps,
                    dropout=config.dropout,
                )
                for _ in range(config.n_l_layers)
            ]
        )
        self.h_layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=config.d_core,
                    n_heads=config.core_n_heads,
                    n_kv_heads=config.core_n_kv_heads,
                    intermediate_size=config.core_intermediate_size,
                    head_dim=config.core_head_dim,
                    rms_norm_eps=config.rms_norm_eps,
                    dropout=config.dropout,
                )
                for _ in range(config.n_h_layers)
            ]
        )

        self.gate_l = RecurrentGate(config.d_core, init_bias=config.gate_init_bias)
        self.gate_h = RecurrentGate(config.d_core, init_bias=config.gate_init_bias)

        # Coda (4L, d=576) + Final Norm + Tied LM Head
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

    def _run_core_stack_dense(
        self,
        layers: nn.ModuleList,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_caches: List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
    ) -> torch.Tensor:
        use_ckpt = (
            self.config.gradient_checkpointing
            and self.training
            and torch.is_grad_enabled()
        )
        for idx, layer in enumerate(layers):
            if use_ckpt:
                x, k, v = ckpt.checkpoint(
                    _dense_block_with_kv, layer, x, cos, sin, use_reentrant=False
                )
            else:
                x, k, v = _dense_block_with_kv(layer, x, cos, sin)
            kv_caches[idx] = (k, v)
        return x

    def _run_core_stack_sparse_init(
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
    ) -> torch.Tensor:
        use_ckpt = (
            self.config.gradient_checkpointing
            and self.training
            and torch.is_grad_enabled()
        )
        for idx, layer in enumerate(layers):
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
        return _gather_seq(x_all, active_pos)

    def _run_core_stack_sparse_reuse(
        self,
        layers: nn.ModuleList,
        x_act: torch.Tensor,
        scatter_pos: torch.Tensor,
        cos_act: torch.Tensor,
        sin_act: torch.Tensor,
        causal_mask: torch.Tensor,
        kv_caches: List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
    ) -> torch.Tensor:
        use_ckpt = (
            self.config.gradient_checkpointing
            and self.training
            and torch.is_grad_enabled()
        )
        for idx, layer in enumerate(layers):
            cache = kv_caches[idx]
            assert cache is not None, "KV cache must be initialized before reuse"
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
        return x_act

    def _single_core_loop_dense(
        self,
        z_h: torch.Tensor,
        z_l: torch.Tensor,
        x0: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        l_kv_caches: List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
        h_kv_caches: List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run one dense core loop over all T tokens (Populates/updates full KV caches)."""
        z_tilde = self.anchor_gate(z_h, x0) if self.config.use_input_anchor else z_h

        for _ in range(self.config.n_micro_steps):
            l_in = self.core_norm_l(z_l + z_tilde)
            l_out = self._run_core_stack_dense(self.l_layers, l_in, cos, sin, l_kv_caches)
            l_out = self.l_out_norm(l_out)
            z_l = z_l + self.gate_l(self.gate_norm_l(z_l)).to(l_out.dtype) * l_out

        h_in = self.core_norm_h(z_tilde + z_l)
        h_out = self._run_core_stack_dense(self.h_layers, h_in, cos, sin, h_kv_caches)
        h_out = self.h_out_norm(h_out)
        z_h_cand = z_tilde + self.gate_h(self.gate_norm_h(z_tilde)).to(h_out.dtype) * h_out
        return z_h_cand, z_l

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
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run one sparse core loop ONLY on active tokens, reusing frozen KV for exited tokens."""
        t = z_h_all.shape[1]
        device = z_h_all.device
        cos_act, sin_act = _gather_rope(cos_all, sin_all, active_pos)
        pos_k = torch.arange(t, device=device, dtype=torch.long)
        # Strictly causal mask: active query at pos_q attends only to keys at pos_k <= pos_q
        causal_mask = (
            pos_k.view(1, 1, t) <= active_pos.unsqueeze(-1)
        ).unsqueeze(1)  # (B, 1, N_act, T)

        z_h_act = _gather_seq(z_h_all, active_pos)
        z_l_act = _gather_seq(z_l_all, active_pos)
        x0_act = _gather_seq(x0_all, active_pos)

        z_tilde_act = (
            self.anchor_gate(z_h_act, x0_act)
            if self.config.use_input_anchor
            else z_h_act
        )

        # Micro L-Module
        for _ in range(self.config.n_micro_steps):
            if l_kv_caches[0] is None:
                # First core pass: initialize full-T KV cache with frozen exited states
                z_tilde_all = _scatter_seq(z_h_all, scatter_pos, z_tilde_act)
                l_in_all = self.core_norm_l(z_l_all + z_tilde_all)
                l_out_act = self._run_core_stack_sparse_init(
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
                )
            else:
                l_in_act = self.core_norm_l(z_l_act + z_tilde_act)
                l_out_act = self._run_core_stack_sparse_reuse(
                    self.l_layers,
                    l_in_act,
                    scatter_pos,
                    cos_act,
                    sin_act,
                    causal_mask,
                    l_kv_caches,
                )
            l_out_act = self.l_out_norm(l_out_act)
            z_l_act = (
                z_l_act
                + self.gate_l(self.gate_norm_l(z_l_act)).to(l_out_act.dtype) * l_out_act
            )

        # Macro H-Module
        if h_kv_caches[0] is None:
            z_tilde_all = _scatter_seq(z_h_all, scatter_pos, z_tilde_act)
            z_l_all_tmp = _scatter_seq(z_l_all, scatter_pos, z_l_act)
            h_in_all = self.core_norm_h(z_tilde_all + z_l_all_tmp)
            h_out_act = self._run_core_stack_sparse_init(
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
            )
        else:
            h_in_act = self.core_norm_h(z_tilde_act + z_l_act)
            h_out_act = self._run_core_stack_sparse_reuse(
                self.h_layers,
                h_in_act,
                scatter_pos,
                cos_act,
                sin_act,
                causal_mask,
                h_kv_caches,
            )
        h_out_act = self.h_out_norm(h_out_act)
        z_h_cand_act = (
            z_tilde_act
            + self.gate_h(self.gate_norm_h(z_tilde_act)).to(h_out_act.dtype) * h_out_act
        )
        return z_h_cand_act, z_l_act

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

        # 1. Embeddings + Prelude (4L, d=576)
        x = self.embed_tokens(input_ids)
        tok_cos, tok_sin = self.token_rotary_emb(seq_len, device=device, dtype=x.dtype)
        h_prelude = self._run_token_stack(self.prelude_layers, x, tok_cos, tok_sin)
        h_prelude_normed = self.prelude_norm(h_prelude)

        # 2. Core Entry Projection -> Immutable Input Anchor X_0 (B, T, d_core)
        x0 = self.in_proj(h_prelude_normed)
        core_cos, core_sin = self.core_rotary_emb(seq_len, device=device, dtype=x0.dtype)

        # Determine routing mode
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

        if not adaptive:
            # Fixed / Forced loop depth k_target (0..K) over all tokens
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
                        z_h, z_l = self._single_core_loop_dense(
                            z_h, z_l, x0, core_cos, core_sin, l_kv_caches, h_kv_caches
                        )
                else:
                    z_h, z_l = self._single_core_loop_dense(
                        z_h, z_l, x0, core_cos, core_sin, l_kv_caches, h_kv_caches
                    )
                loops_executed = k
                executed_loops_per_tok = executed_loops_per_tok + 1.0
                loop_states.append(z_h)

            expected_loops = executed_loops_per_tok
            mean_entry_prob = torch.tensor(
                1.0 if k_target > 0 else 0.0, device=device, dtype=torch.float32
            )
            frac_zero_loops = 1.0 if k_target == 0 else 0.0
            frac_deep_loops = 1.0 if k_target >= 2 else 0.0
        else:
            # Strictly Causal Per-Token Adaptive Depth Routing (MoR, 0..K_max loops)
            thresh = float(self.config.router_threshold)
            p_enter = self.router0(x0)  # (B, T) in (0, 1), strictly per-token
            mean_entry_prob = p_enter.mean()

            rem_prob = p_enter  # Survival prob of entering loop 1
            expected_loops = rem_prob  # Soft E[k] accumulator
            active_mask = p_enter >= thresh  # (B, T) bool
            step_gate_all = p_enter  # Multiplicative router gate for loop 1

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
                    # All T tokens are active: fastest Flash SDPA dense path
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
                            z_h_cand, z_l_cand = self._single_core_loop_dense(
                                z_h, z_l, x0, core_cos, core_sin, l_kv_caches, h_kv_caches
                            )
                    else:
                        z_h_cand, z_l_cand = self._single_core_loop_dense(
                            z_h, z_l, x0, core_cos, core_sin, l_kv_caches, h_kv_caches
                        )
                    g = step_gate_all.to(z_h.dtype).unsqueeze(-1)
                    z_h = z_h + g * (z_h_cand - z_h)
                    z_l = z_l + g * (z_l_cand - z_l)
                else:
                    # Sparse active-token path with frozen KV reuse for exited tokens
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
                            z_h_cand_act, z_l_cand_act = self._single_core_loop_sparse(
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
                    else:
                        z_h_cand_act, z_l_cand_act = self._single_core_loop_sparse(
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
                    z_h_act_old = _gather_seq(z_h, active_pos)
                    z_l_act_old = _gather_seq(z_l, active_pos)
                    g_act = torch.gather(step_gate_all, dim=1, index=active_pos)
                    g_act = g_act.to(z_h.dtype).unsqueeze(-1)
                    z_h_act_new = z_h_act_old + g_act * (z_h_cand_act - z_h_act_old)
                    z_l_act_new = z_l_act_old + g_act * (z_l_cand_act - z_l_act_old)
                    z_h = _scatter_seq(z_h, scatter_pos, z_h_act_new)
                    z_l = _scatter_seq(z_l, scatter_pos, z_l_act_new)

                loop_states.append(z_h)

                # Decide which active tokens continue to loop k + 1 (strictly per-token)
                if k < k_target:
                    if active_pos is None:
                        p_cont_all = self.router_k(z_h, z_h_prev)  # (B, T)
                    else:
                        assert scatter_pos is not None and valid_q is not None
                        z_h_curr_act = _gather_seq(z_h, active_pos)
                        z_h_prev_act = _gather_seq(z_h_prev, active_pos)
                        p_cont_act = self.router_k(z_h_curr_act, z_h_prev_act)
                        p_cont_act = p_cont_act * valid_q.float()
                        # Scatter back into (B, T) with zeros for already-exited tokens
                        trash = torch.zeros((b, 1), device=device, dtype=torch.float32)
                        p_buf = torch.zeros((b, seq_len + 1), device=device, dtype=torch.float32)
                        p_buf = p_buf.scatter(dim=1, index=scatter_pos, src=p_cont_act)
                        p_cont_all = p_buf[:, :seq_len]
                        del trash

                    rem_prob = rem_prob * p_cont_all
                    expected_loops = expected_loops + rem_prob
                    active_mask = active_mask & (p_cont_all >= thresh)
                    step_gate_all = p_cont_all

        # 3. Core Exit Projection + Prelude Residual + Coda (4L, d=576)
        z_core_out = self.out_proj(self.core_out_norm(z_h))
        if self.config.use_prelude_residual:
            h_coda = h_prelude + z_core_out
        else:
            h_coda = z_core_out

        h_coda = self._run_token_stack(self.coda_layers, h_coda, tok_cos, tok_sin)
        final_hidden = self.final_norm(h_coda)

        # 4. Composite 3-Loss Objective & Diagnostics
        aux_losses: Dict[str, torch.Tensor] = {}
        metrics: Dict[str, float] = {
            "avg_loops": float(executed_loops_per_tok.mean().item()),
            "expected_loops": float(expected_loops.detach().mean().item()),
            "frac_zero_loops": float(frac_zero_loops),
            "frac_deep_loops": float(frac_deep_loops),
            "loops_executed": float(loops_executed),
        }

        # L_STP: Semantic Tube Prediction on final hidden states + loop trajectory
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

        # L_budget: Target average loops (+ entry rate stabilizer to prevent degenerate 1-loop collapse)
        if adaptive and self.config.lambda_budget > 0.0:
            budget_loss = (expected_loops.mean() - float(self.config.target_avg_loops)).pow(2)
            if self.config.target_entry_rate > 0.0:
                entry_loss = (
                    mean_entry_prob - float(self.config.target_entry_rate)
                ).pow(2)
                budget_loss = budget_loss + entry_loss
        else:
            budget_loss = torch.zeros((), device=device, dtype=torch.float32)
        aux_losses["budget_loss"] = budget_loss
        metrics["budget_loss"] = float(budget_loss.detach().item())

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
