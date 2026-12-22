"""Shared Transformer building blocks for Baseline (Model A) and Causal-SLM (Model B).

Matches HuggingFaceTB/SmolLM2-135M conventions:
  - Pre-norm RMSNorm (FP32 variance accumulation)
  - Grouped Query Attention (GQA) with RoPE and PyTorch SDPA
  - SwiGLU feed-forward network (no bias)
"""

from __future__ import annotations

import dataclasses
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclasses.dataclass
class ModelOutput:
    """Unified forward output shared by Baseline and Causal-SLM."""

    loss: Optional[torch.Tensor] = None
    ntp_loss: Optional[torch.Tensor] = None
    stp_loss: Optional[torch.Tensor] = None
    aux_losses: Dict[str, torch.Tensor] = dataclasses.field(default_factory=dict)
    metrics: Dict[str, float] = dataclasses.field(default_factory=dict)
    hidden_states: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with FP32 variance accumulation."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE) with lazy cache extension."""

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 2048,
        theta: float = 100000.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        self.head_dim = int(head_dim)
        self.theta = float(theta)

        inv_freq = 1.0 / (
            self.theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._max_seq_len_cached: int = 0
        self.register_buffer("_cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("_sin_cached", torch.empty(0), persistent=False)
        self._build_cache(max_seq_len, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)  # (seq_len, head_dim)
        self._cos_cached = emb.cos()[None, None, :, :]  # (1, 1, seq_len, head_dim)
        self._sin_cached = emb.sin()[None, None, :, :]
        self._max_seq_len_cached = seq_len

    def forward(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self._max_seq_len_cached or self._cos_cached.device != device:
            self._build_cache(max(seq_len, self._max_seq_len_cached), device=device)
        cos = self._cos_cached[:, :, :seq_len, :].to(dtype=dtype)
        sin = self._sin_cached[:, :, :seq_len, :].to(dtype=dtype)
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to Q and K of shape `(B, H, T, D)`."""
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat KV heads `(B, H_kv, T, D)` -> `(B, H_kv * n_rep, T, D)`."""
    if n_rep == 1:
        return x
    b, h_kv, t, d = x.shape
    return (
        x[:, :, None, :, :]
        .expand(b, h_kv, n_rep, t, d)
        .reshape(b, h_kv * n_rep, t, d)
    )


class GroupedQueryAttention(nn.Module):
    """Grouped Query Attention (GQA) with RoPE and Flash/MemEfficient SDPA."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: Optional[int] = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if n_heads % n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})"
            )
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = int(head_dim) if head_dim is not None else d_model // n_heads
        self.dropout = float(dropout)

        self.q_proj = nn.Linear(d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = True,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        drop_p = self.dropout if self.training else 0.0
        # PyTorch SDPA disallows passing both attn_mask and is_causal=True
        use_causal = is_causal and (attn_mask is None)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=drop_p,
            is_causal=use_causal,
        )
        out = out.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    """Llama-style SwiGLU FFN: down(silu(gate(x)) * up(x))."""

    def __init__(self, d_model: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.up_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """Pre-norm Llama-style Transformer block (RMSNorm + GQA + SwiGLU)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        intermediate_size: int,
        head_dim: Optional[int] = None,
        rms_norm_eps: float = 1e-5,
        dropout: float = 0.0,
        ffn: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(d_model, eps=rms_norm_eps)
        self.self_attn = GroupedQueryAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            dropout=dropout,
        )
        self.post_attention_layernorm = RMSNorm(d_model, eps=rms_norm_eps)
        self.mlp = ffn if ffn is not None else SwiGLU(d_model, intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = True,
    ) -> torch.Tensor:
        x = x + self.self_attn(
            self.input_layernorm(x),
            cos=cos,
            sin=sin,
            attn_mask=attn_mask,
            is_causal=is_causal,
        )
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


def init_llama_weights(
    module: nn.Module,
    initializer_range: float = 0.02,
    n_residual_layers: int = 30,
) -> None:
    """Standard Llama/GPT-2 scaled residual initialization."""
    std = float(initializer_range)
    res_std = std / ((2.0 * max(1, n_residual_layers)) ** 0.5)

    for name, mod in module.named_modules():
        if isinstance(mod, nn.Linear):
            if name.endswith(("o_proj", "down_proj")):
                nn.init.normal_(mod.weight, mean=0.0, std=res_std)
            else:
                nn.init.normal_(mod.weight, mean=0.0, std=std)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
        elif isinstance(mod, nn.Embedding):
            nn.init.normal_(mod.weight, mean=0.0, std=std)
        elif isinstance(mod, RMSNorm):
            nn.init.ones_(mod.weight)
