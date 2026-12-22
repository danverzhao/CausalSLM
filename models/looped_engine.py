"""Stage 2: Nested Zoomable Function Engine (F) for Causal-SLM (README Section 5).

Components:
  1. Optional K=16 learnable Latent Variable Slots prepended to Z_causal (strictly causal).
  2. Two-timescale HRM-style Looped Core:
       - Slow Macro H-Module (default 6 Transformer layers)
       - Fast Micro L-Module (default 6 Transformer layers, dense SwiGLU or Top-2 MoE)
  3. Zero-initialized per-token recurrent gates (b_g = -4.0) preventing norm explosion
     across loops while preserving non-zero step-1 gradient flow.
  4. Surprise / Halting Gate (ACT confidence head) inspecting [Z_H^(k), ||dZ_H||]:
       - Training: Random deep supervision (k ~ Uniform{1..K_max}) + 1-step gradient
         approximation (with straight-through Z_0 connection for full Inverse Renderer
         gradient flow) + halting-gated final blend so L_NTP and L_halt jointly train
         surprise-based halting without collapsing to q=1.
       - Inference: Strictly per-position causal halting (early exit when all valid
         concepts halt; frozen positions never change if later tokens keep looping)
         plus `force_loops` override for Loop-Depth Scaling evaluation.
"""

from __future__ import annotations

import dataclasses
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt

from losses.aux_losses import moe_load_balancing_loss
from models.components import RMSNorm, RotaryEmbedding, SwiGLU, TransformerBlock


@dataclasses.dataclass
class LoopedEngineOutput:
    z_out: torch.Tensor                  # (B, M_max, d_causal)
    ponder_cost: torch.Tensor            # (B, M_max) per-concept ACT ponder cost
    avg_loops: float                     # Mean executed loops over valid concepts
    loops_executed: int                  # Max loop count executed for this batch
    loop_states: List[torch.Tensor]      # [Z^(0), Z^(1), ..., Z^(K)] on concept slice
    moe_aux_loss: torch.Tensor           # Scalar FP32 MoE load-balancing loss (0 if dense)


class RecurrentGate(nn.Module):
    """Per-token zero-initialized recurrent update gate: g = sigmoid(W_g z + b_g)."""

    def __init__(self, dim: int, init_bias: float = -4.0) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=True)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.proj.bias, float(init_bias))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.proj(z))


class HaltingHead(nn.Module):
    """Surprise / ACT confidence head inspecting normalized state and relative delta.

    Normalizing `z_curr` and measuring dimensionless relative change
    `||z_curr - z_prev|| / (||z_prev|| + eps)` prevents hidden-state scale from
    saturating the halting sigmoid to 1.0.
    """

    def __init__(
        self, dim: int, init_bias: float = -1.0, eps: float = 1e-6
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.state_norm = RMSNorm(dim, eps=eps)
        self.head = nn.Linear(dim + 1, 1, bias=True)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.head.bias, float(init_bias))

    def forward(self, z_curr: torch.Tensor, z_prev: torch.Tensor) -> torch.Tensor:
        """Return halting probability `q_k` in `(0, 1)` of shape `(B, M)`."""
        z_normed = self.state_norm(z_curr).float()
        delta = (z_curr - z_prev).float()
        delta_rms = torch.sqrt(delta.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        prev_rms = torch.sqrt(z_prev.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        rel_delta = (delta_rms / prev_rms.clamp_min(1e-3)).clamp(0.0, 10.0)
        feats = torch.cat([z_normed, rel_delta], dim=-1).to(self.head.weight.dtype)
        logits = self.head(feats).squeeze(-1)
        return torch.sigmoid(logits.float())


class SparseMoEFFN(nn.Module):
    """Fine-grained Top-K Sparse MoE SwiGLU FFN for the fast Micro L-Module."""

    def __init__(
        self,
        d_model: int,
        moe_intermediate_size: int = 1024,
        num_experts: int = 8,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        if top_k <= 0 or top_k > num_experts:
            raise ValueError(f"top_k ({top_k}) must be in [1, {num_experts}]")
        self.d_model = int(d_model)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)

        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLU(d_model, moe_intermediate_size) for _ in range(num_experts)]
        )
        self.last_aux_loss: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        router_logits = self.router(x).float()  # (B, S, E)
        router_probs = F.softmax(router_logits, dim=-1)  # (B, S, E)

        topk_vals, topk_idx = torch.topk(router_probs, k=self.top_k, dim=-1)  # (B, S, K)
        topk_weights = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        self.last_aux_loss = moe_load_balancing_loss(
            router_probs=router_probs,
            expert_indices=topk_idx,
            num_experts=self.num_experts,
        )

        x_flat = x.reshape(-1, d)  # (N, D)
        idx_flat = topk_idx.reshape(-1, self.top_k)  # (N, K)
        w_flat = topk_weights.reshape(-1, self.top_k).to(x.dtype)  # (N, K)

        out_flat = torch.zeros_like(x_flat)
        for e_idx, expert in enumerate(self.experts):
            # Find (token_idx, slot_k) pairs routed to expert e_idx
            tok_pos, slot_k = torch.where(idx_flat == e_idx)
            if tok_pos.numel() == 0:
                continue
            expert_in = x_flat.index_select(0, tok_pos)
            expert_out = expert(expert_in)
            gates = w_flat[tok_pos, slot_k].unsqueeze(-1)
            out_flat.index_add_(0, tok_pos, expert_out * gates)

        return out_flat.reshape(b, s, d)


class NestedFunctionEngine(nn.Module):
    """Stage 2: Two-timescale HRM Looped Core with Latent Slots & ACT Halting."""

    def __init__(
        self,
        d_causal: int = 768,
        n_h_layers: int = 6,
        n_l_layers: int = 6,
        n_heads: int = 12,
        n_kv_heads: int = 4,
        head_dim: int = 64,
        core_intermediate_size: int = 2048,
        max_seq_len: int = 2048,
        rope_theta: float = 100000.0,
        rms_norm_eps: float = 1e-5,
        dropout: float = 0.0,
        n_latent_slots: int = 16,
        use_latent_slots: bool = True,
        n_micro_steps: int = 1,
        max_loops: int = 4,
        fixed_loops: int = 0,
        use_halting: bool = True,
        halting_eps: float = 0.01,
        halting_threshold: float = 0.5,
        gate_init_bias: float = -2.0,
        one_step_grad: bool = False,
        max_grad_loops: int = 4,
        use_moe: bool = False,
        moe_num_experts: int = 8,
        moe_top_k: int = 2,
        moe_intermediate_size: int = 1024,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.d_causal = int(d_causal)
        self.n_latent_slots = int(n_latent_slots) if use_latent_slots else 0
        self.use_latent_slots = bool(use_latent_slots)
        self.n_micro_steps = max(1, int(n_micro_steps))
        self.max_loops = max(1, int(max_loops))
        self.fixed_loops = int(fixed_loops)
        self.use_halting = bool(use_halting)
        self.halting_eps = float(halting_eps)
        self.halting_threshold = float(halting_threshold)
        self.one_step_grad = bool(one_step_grad)
        self.max_grad_loops = max(1, int(max_grad_loops))
        self.use_moe = bool(use_moe)
        self.gradient_checkpointing = bool(gradient_checkpointing)

        if self.use_latent_slots and self.n_latent_slots > 0:
            self.latent_slots = nn.Parameter(
                torch.randn(1, self.n_latent_slots, d_causal) * 0.02
            )
        else:
            self.register_parameter("latent_slots", None)

        self.rotary_emb = RotaryEmbedding(
            head_dim=head_dim,
            max_seq_len=max_seq_len + self.n_latent_slots,
            theta=rope_theta,
        )

        self.core_norm_l = RMSNorm(d_causal, eps=rms_norm_eps)
        self.core_norm_h = RMSNorm(d_causal, eps=rms_norm_eps)
        self.l_out_norm = RMSNorm(d_causal, eps=rms_norm_eps)
        self.h_out_norm = RMSNorm(d_causal, eps=rms_norm_eps)
        self.gate_norm_l = RMSNorm(d_causal, eps=rms_norm_eps)
        self.gate_norm_h = RMSNorm(d_causal, eps=rms_norm_eps)

        self.l_layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_causal,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    intermediate_size=core_intermediate_size,
                    head_dim=head_dim,
                    rms_norm_eps=rms_norm_eps,
                    dropout=dropout,
                    ffn=(
                        SparseMoEFFN(
                            d_model=d_causal,
                            moe_intermediate_size=moe_intermediate_size,
                            num_experts=moe_num_experts,
                            top_k=moe_top_k,
                        )
                        if self.use_moe
                        else None
                    ),
                )
                for _ in range(n_l_layers)
            ]
        )

        self.h_layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_causal,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    intermediate_size=core_intermediate_size,
                    head_dim=head_dim,
                    rms_norm_eps=rms_norm_eps,
                    dropout=dropout,
                )
                for _ in range(n_h_layers)
            ]
        )

        self.gate_l = RecurrentGate(d_causal, init_bias=gate_init_bias)
        self.gate_h = RecurrentGate(d_causal, init_bias=gate_init_bias)
        self.halt_head = HaltingHead(d_causal, init_bias=-1.0)
        self.out_norm = RMSNorm(d_causal, eps=rms_norm_eps)

    def _run_stack(
        self,
        layers: nn.ModuleList,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        moe_losses: List[torch.Tensor] = []
        for layer in layers:
            if use_ckpt:
                x = ckpt.checkpoint(layer, x, cos, sin, use_reentrant=False)
            else:
                x = layer(x, cos=cos, sin=sin)
            if self.use_moe and isinstance(layer.mlp, SparseMoEFFN):
                if layer.mlp.last_aux_loss is not None:
                    moe_losses.append(layer.mlp.last_aux_loss)
                    layer.mlp.last_aux_loss = None

        if moe_losses:
            moe_loss = torch.stack(moe_losses).mean()
        else:
            moe_loss = torch.zeros((), device=x.device, dtype=torch.float32)
        return x, moe_loss

    def _single_outer_step(
        self,
        z_h: torch.Tensor,
        z_l: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        moe_losses: List[torch.Tensor] = []

        # Fast Micro-Loop (L-Module) — unit-RMS bounded update
        for _ in range(self.n_micro_steps):
            l_in = self.core_norm_l(z_l + z_h)
            l_out, m_loss = self._run_stack(self.l_layers, l_in, cos, sin)
            l_out = self.l_out_norm(l_out)
            z_l = z_l + self.gate_l(self.gate_norm_l(z_l)).to(l_out.dtype) * l_out
            if self.use_moe:
                moe_losses.append(m_loss)

        # Slow Macro-Loop (H-Module) — unit-RMS bounded update
        h_in = self.core_norm_h(z_h + z_l)
        h_out, _ = self._run_stack(self.h_layers, h_in, cos, sin)
        h_out = self.h_out_norm(h_out)
        z_h = z_h + self.gate_h(self.gate_norm_h(z_h)).to(h_out.dtype) * h_out

        moe_loss = (
            torch.stack(moe_losses).mean()
            if moe_losses
            else torch.zeros((), device=z_h.device, dtype=torch.float32)
        )
        return z_h, z_l, moe_loss

    def forward(
        self,
        z_causal: torch.Tensor,
        concept_valid_mask: torch.Tensor,
        force_loops: Optional[int] = None,
    ) -> LoopedEngineOutput:
        b, m_max, d = z_causal.shape
        device = z_causal.device
        k_slots = self.n_latent_slots

        if self.latent_slots is not None and k_slots > 0:
            slots = self.latent_slots.to(z_causal.dtype).expand(b, -1, -1)
            z_0 = torch.cat([slots, z_causal], dim=1)  # (B, K + M_max, D)
        else:
            z_0 = z_causal

        seq_len = z_0.shape[1]
        cos, sin = self.rotary_emb(seq_len, device=device, dtype=z_0.dtype)

        # Determine number of loops to run
        if force_loops is not None:
            k_target = max(1, int(force_loops))
            dynamic_eval_halt = False
        elif self.fixed_loops > 0:
            k_target = self.fixed_loops
            dynamic_eval_halt = False
        elif not self.use_halting:
            k_target = self.max_loops
            dynamic_eval_halt = False
        elif self.training:
            # With multi-loop BPTT (one_step_grad=False), run full max_loops with
            # PonderNet geometric halting so expected loops in [1, max_loops] are
            # calibrated cleanly against target_loops; with one_step_grad=True,
            # use random deep supervision in {1 .. max_loops}.
            if self.one_step_grad:
                k_target = int(torch.randint(1, self.max_loops + 1, (1,)).item())
            else:
                k_target = self.max_loops
            dynamic_eval_halt = False
        else:
            # Adaptive per-position causal early halting at inference up to max_loops
            k_target = self.max_loops
            dynamic_eval_halt = True

        z_h = z_0
        z_l = z_0
        loop_states: List[torch.Tensor] = [z_0[:, k_slots:, :]]
        moe_losses: List[torch.Tensor] = []

        if self.training:
            # Determine how many leading loops run detached vs full multi-loop BPTT
            grad_loops = 1 if self.one_step_grad else min(k_target, self.max_grad_loops)
            n_detached = max(0, k_target - grad_loops)

            rem_prob = torch.ones((b, m_max), device=device, dtype=torch.float32)
            ponder_acc = torch.zeros((b, m_max), device=device, dtype=torch.float32)
            z_acc = torch.zeros((b, m_max, d), device=device, dtype=z_0.dtype)

            if n_detached > 0:
                # Disable autocast weight caching inside no_grad() so detached bf16
                # weight casts never pollute the outer autocast cache used by the
                # differentiable loop(s) (critical for gradient checkpointing!).
                amp_active = torch.is_autocast_enabled(device.type)
                amp_dtype = (
                    torch.get_autocast_dtype(device.type)
                    if amp_active
                    else z_0.dtype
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
                    for _ in range(n_detached):
                        z_h_prev = z_h
                        z_h, z_l, _ = self._single_outer_step(z_h, z_l, cos, sin)
                        z_h_c = z_h[:, k_slots:, :]
                        loop_states.append(z_h_c)
                        if self.use_halting:
                            q_k = self.halt_head(z_h_c, z_h_prev[:, k_slots:, :])
                            p_k = rem_prob * q_k
                            z_acc = z_acc + p_k.to(z_h_c.dtype).unsqueeze(-1) * z_h_c
                            ponder_acc = ponder_acc + rem_prob
                            rem_prob = rem_prob * (1.0 - q_k)

                # Straight-through gradient bridge to Z_0 (exact forward value)
                z_h = z_h.detach() + (z_0 - z_0.detach())
                z_l = z_l.detach() + (z_0 - z_0.detach())

            # Differentiable loop(s)
            n_diff = k_target - n_detached
            last_q: Optional[torch.Tensor] = None
            last_prev_c: Optional[torch.Tensor] = None
            for step_idx in range(n_diff):
                z_h_prev = z_h
                z_h, z_l, m_loss = self._single_outer_step(z_h, z_l, cos, sin)
                if self.use_moe:
                    moe_losses.append(m_loss)
                z_h_c = z_h[:, k_slots:, :]
                z_prev_c = z_h_prev[:, k_slots:, :]
                loop_states.append(z_h_c)
                if self.use_halting:
                    q_k = self.halt_head(z_h_c, z_prev_c)
                    is_last = step_idx == (n_diff - 1)
                    if not is_last:
                        p_k = rem_prob * q_k
                        z_acc = z_acc + p_k.to(z_h_c.dtype).unsqueeze(-1) * z_h_c
                        ponder_acc = ponder_acc + rem_prob
                        rem_prob = rem_prob * (1.0 - q_k)
                    else:
                        last_q = q_k
                        last_prev_c = z_prev_c

            z_h_final_c = z_h[:, k_slots:, :]
            if self.use_halting and last_q is not None and last_prev_c is not None:
                if n_diff >= 2:
                    # Multi-loop PonderNet ACT: Z_acc already carries full gradients
                    # through q_1 .. q_{K-1} and Z^(1) .. Z^(K-1); final step commits
                    # exact remaining probability mass rem_prob to Z^(K).
                    z_out_c = z_acc + rem_prob.to(z_h_final_c.dtype).unsqueeze(-1) * z_h_final_c
                    # Exact expected number of loops E[K] = sum_{j=1..K} R_{j-1} in [1, K]
                    ponder_cost = ponder_acc + rem_prob
                else:
                    # Single differentiable loop (k_target=1 or one_step_grad=True):
                    # blend final delta by (1 - q_k) so L_NTP also trains halt_head.
                    q_cast = last_q.to(z_h_final_c.dtype).unsqueeze(-1)
                    z_final_step = last_prev_c + (1.0 - q_cast) * (z_h_final_c - last_prev_c)
                    z_out_c = z_acc + rem_prob.to(z_h_final_c.dtype).unsqueeze(-1) * z_final_step
                    ponder_cost = ponder_acc + rem_prob * (1.0 + (1.0 - last_q))
            else:
                z_out_c = z_h_final_c
                ponder_cost = torch.full(
                    (b, m_max), float(k_target), device=device, dtype=torch.float32
                )

            loops_executed = k_target
            valid_f = concept_valid_mask.float()
            avg_loops = float(
                ((ponder_cost.detach() * valid_f).sum() / valid_f.sum().clamp_min(1.0)).item()
            )
        else:
            # Evaluation / Inference path with strictly per-position causal PonderNet halting!
            # Uses the exact same geometric survival probability rem_prob as training:
            # position m halts when q_k[m] >= halting_threshold (or rem_prob <= halting_eps),
            # freezing (z_h, z_l, z_acc) so later tokens NEVER affect earlier positions.
            rem_prob = torch.ones((b, m_max), device=device, dtype=torch.float32)
            still_active = torch.ones((b, m_max), device=device, dtype=torch.bool)
            n_updates = torch.zeros((b, m_max), device=device, dtype=torch.float32)
            z_acc = torch.zeros((b, m_max, d), device=device, dtype=z_0.dtype)
            loops_executed = 0

            for k in range(1, k_target + 1):
                z_h_prev = z_h
                z_l_prev = z_l
                z_h_cand, z_l_cand, m_loss = self._single_outer_step(z_h, z_l, cos, sin)
                if self.use_moe:
                    moe_losses.append(m_loss)
                loops_executed = k

                if dynamic_eval_halt:
                    # Freeze already-halted concept positions (slots remain active causally)
                    if k_slots > 0:
                        slot_active = torch.ones(
                            (b, k_slots), device=device, dtype=torch.bool
                        )
                        full_active = torch.cat([slot_active, still_active], dim=1)
                    else:
                        full_active = still_active

                    z_h = torch.where(full_active.unsqueeze(-1), z_h_cand, z_h_prev)
                    z_l = torch.where(full_active.unsqueeze(-1), z_l_cand, z_l_prev)

                    z_h_c = z_h[:, k_slots:, :]
                    z_prev_c = z_h_prev[:, k_slots:, :]
                    loop_states.append(z_h_c)

                    q_k = self.halt_head(z_h_c, z_prev_c)
                    is_last = k == k_target
                    if is_last:
                        step_weight = rem_prob * still_active.float()
                        newly_halted = still_active
                    else:
                        rem_next = rem_prob * (1.0 - q_k)
                        will_halt = (q_k >= self.halting_threshold) | (
                            rem_next <= self.halting_eps
                        )
                        newly_halted = still_active & will_halt
                        step_weight = torch.where(
                            newly_halted,
                            rem_prob,
                            rem_prob * q_k * still_active.float(),
                        )

                    z_acc = z_acc + step_weight.to(z_h_c.dtype).unsqueeze(-1) * z_h_c
                    rem_prob = (rem_prob - step_weight).clamp_min(0.0)
                    n_updates = n_updates + still_active.float()
                    still_active = still_active & (~newly_halted)

                    # Early-exit batch only when ALL valid concept positions have halted
                    if not (still_active & concept_valid_mask).any():
                        break
                else:
                    z_h = z_h_cand
                    z_l = z_l_cand
                    loop_states.append(z_h[:, k_slots:, :])
                    n_updates = n_updates + 1.0

            z_out_c = z_acc if dynamic_eval_halt else z_h[:, k_slots:, :]
            ponder_cost = n_updates
            valid_f = concept_valid_mask.float()
            avg_loops = float(
                ((n_updates * valid_f).sum() / valid_f.sum().clamp_min(1.0)).item()
            )

        z_out_c = self.out_norm(z_out_c)
        z_out_c = z_out_c * concept_valid_mask.unsqueeze(-1).to(z_out_c.dtype)

        moe_aux_loss = (
            torch.stack(moe_losses).mean()
            if moe_losses
            else torch.zeros((), device=device, dtype=torch.float32)
        )

        return LoopedEngineOutput(
            z_out=z_out_c,
            ponder_cost=ponder_cost,
            avg_loops=avg_loops,
            loops_executed=loops_executed,
            loop_states=loop_states,
            moe_aux_loss=moe_aux_loss,
        )
