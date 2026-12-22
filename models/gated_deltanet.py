"""Pure-PyTorch Chunkwise Parallel Gated DeltaNet (Yang et al., ICLR 2025).

Implements the exact erase-and-write matrix working-memory recurrence:
    e_t = alpha_t * (k_t @ S_{t-1}) - v_t        (in-context prediction error / surprise)
    S_t = alpha_t * S_{t-1} - beta_t * k_t^T e_t
        = alpha_t * S_{t-1} (I - beta_t k_t^T k_t) + beta_t k_t^T v_t
    o_t = q_t @ S_t

Key design details for native Windows RTX 4070 (zero Triton dependency):
  - Strictly causal depthwise Conv1d (kernel_size=4) on Q, K, V
  - L2-normalized Q, K for bounded Householder-like erase eigenvalues in (0, 1)
  - WY-representation chunkwise parallel scan (`chunk_size = 64`) using batched
    `torch.linalg.solve_triangular` + FP32 state accumulation for BF16 stability
  - Returns exact dimensionless per-token surprise `||e_t||_2 / (||v_t||_2 + eps)`
    averaged across heads to drive Delta-MoR's adaptive depth router
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.components import RMSNorm, SwiGLU


def gated_deltanet_recurrent_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact step-by-step reference recurrence in FP32/FP64 (used for unit testing).

    Args:
        q, k, v: `(B, H, T, D)`
        alpha, beta: `(B, H, T)` in `(0, 1)`
    Returns:
        out: `(B, H, T, D)`
        surprise: `(B, H, T)` exact `||alpha_t (k_t @ S_{t-1}) - v_t||_2`
    """
    b, h, t, d = q.shape
    dtype = q.dtype
    calc_dtype = torch.float64 if dtype == torch.float64 else torch.float32

    qf = q.to(calc_dtype)
    kf = k.to(calc_dtype)
    vf = v.to(calc_dtype)
    af = alpha.to(calc_dtype)
    bf = beta.to(calc_dtype)

    state = torch.zeros((b, h, d, d), device=q.device, dtype=calc_dtype)
    outs = []
    surprises = []
    for i in range(t):
        q_i = qf[:, :, i, :]  # (B, H, D)
        k_i = kf[:, :, i, :]
        v_i = vf[:, :, i, :]
        a_i = af[:, :, i]     # (B, H)
        b_i = bf[:, :, i]

        # Prior decayed prediction: alpha_t * (k_t @ S_{t-1})
        decayed_state = a_i[..., None, None] * state
        pred_v = torch.einsum("bhd,bhde->bhe", k_i, decayed_state)
        err = pred_v - v_i
        surprises.append(torch.linalg.vector_norm(err, dim=-1))

        # S_t = alpha_t * S_{t-1} + beta_t * k_t^T (v_t - pred_v)
        u_i = b_i[..., None] * (-err)
        state = decayed_state + torch.einsum("bhd,bhe->bhde", k_i, u_i)
        o_i = torch.einsum("bhd,bhde->bhe", q_i, state)
        outs.append(o_i)

    out = torch.stack(outs, dim=2).to(dtype)
    surprise = torch.stack(surprises, dim=2)
    return out, surprise


def gated_deltanet_chunkwise(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Chunkwise parallel WY-representation Gated DeltaNet with FP32 state scan.

    Mathematically identical to `gated_deltanet_recurrent_ref` while reducing
    sequential steps by `chunk_size` with full GPU Tensor-Core matmul parallelism:
      - Keeps log-decay & unit-lower-triangular WY solve in FP32 (or FP64 for tests)
      - Accumulates inter-chunk recurrent state `S_c` in FP32 for BF16 stability
      - Runs heavy GEMMs in `q.dtype` (BF16 on CUDA) with batched parallel output
        projection outside the chunk loop and zero-matmul surprise `||u_eff|| / beta`

    Args:
        q, k, v: `(B, H, T, D)`
        alpha, beta: `(B, H, T)` in `(0, 1)`
        chunk_size: Chunk length (default 64; 128 recommended for T=2048 on GPU)
    Returns:
        out: `(B, H, T, D)` in input dtype
        surprise: `(B, H, T)` exact `||alpha_t (k_t @ S_{t-1}) - v_t||_2`
    """
    b, h, orig_t, d = q.shape
    in_dtype = q.dtype
    is_fp64 = in_dtype == torch.float64
    state_dtype = torch.float64 if is_fp64 else torch.float32
    mm_dtype = torch.float64 if is_fp64 else in_dtype
    c = min(int(chunk_size), max(1, orig_t)) if orig_t <= int(chunk_size) else int(chunk_size)

    # Pad sequence length to a multiple of chunk_size (inactive pad has alpha=1, beta=0)
    pad_len = (c - (orig_t % c)) % c
    qm = q.to(mm_dtype)
    km = k.to(mm_dtype)
    vm = v.to(mm_dtype)
    af = alpha.to(state_dtype).clamp(1e-5, 1.0 - 1e-6)
    bf = beta.to(state_dtype)

    if pad_len > 0:
        qm = F.pad(qm, (0, 0, 0, pad_len))
        km = F.pad(km, (0, 0, 0, pad_len))
        vm = F.pad(vm, (0, 0, 0, pad_len))
        af = F.pad(af, (0, pad_len), value=1.0)
        bf = F.pad(bf, (0, pad_len), value=0.0)

    t_pad = qm.shape[2]
    n_chunks = t_pad // c

    qc = qm.view(b, h, n_chunks, c, d)
    kc = km.view(b, h, n_chunks, c, d)
    vc = vm.view(b, h, n_chunks, c, d)
    ac = af.view(b, h, n_chunks, c)
    bc = bf.view(b, h, n_chunks, c)

    # Cumulative log-decay inside each chunk: g_i = sum_{j=0..i} log(alpha_j) <= 0
    g = torch.cumsum(torch.log(ac), dim=-1)  # (B, H, N_c, C)
    exp_g = torch.exp(g)

    tril_inc = torch.tril(
        torch.ones((c, c), device=q.device, dtype=torch.bool), diagonal=0
    )
    tril_strict = torch.tril(
        torch.ones((c, c), device=q.device, dtype=torch.bool), diagonal=-1
    )
    g_diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp_max(0.0)
    gamma_inc = (torch.exp(g_diff) * tril_inc.to(state_dtype)).to(mm_dtype)
    gamma_strict = torch.exp(g_diff) * tril_strict.to(state_dtype)

    # Parallel intra-chunk WY solve across ALL chunks simultaneously
    kk = torch.matmul(kc, kc.transpose(-1, -2)).to(state_dtype)
    eye = torch.eye(c, device=q.device, dtype=state_dtype)
    lhs = eye + bc.unsqueeze(-1) * (kk * gamma_strict)

    rhs_w = (bc * exp_g).unsqueeze(-1) * kc.to(state_dtype)
    rhs_u = bc.unsqueeze(-1) * vc.to(state_dtype)
    rhs_both = torch.cat([rhs_w, rhs_u], dim=-1)
    sol_both = torch.linalg.solve_triangular(
        lhs, rhs_both, upper=False, unitriangular=True
    ).to(mm_dtype)
    w_all = sol_both[..., :d]   # (B, H, N_c, C, D)
    u0_all = sol_both[..., d:]  # (B, H, N_c, C, D)

    g_end = g[..., -1]  # (B, H, N_c)
    decay_end = torch.exp(g_end)
    k_to_end = (
        kc.to(state_dtype) * torch.exp((g_end.unsqueeze(-1) - g).clamp_max(0.0)).unsqueeze(-1)
    ).to(mm_dtype)

    # Sequential inter-chunk state scan: ONLY 2 matmuls per chunk, FP32 state accumulation
    state = torch.zeros((b, h, d, d), device=q.device, dtype=state_dtype)
    states_list = []
    u_eff_list = []

    for idx in range(n_chunks):
        st_mm = state.to(mm_dtype)
        states_list.append(st_mm)
        u_eff = u0_all[:, :, idx] - torch.matmul(w_all[:, :, idx], st_mm)
        u_eff_list.append(u_eff)
        state = decay_end[:, :, idx, None, None] * state + torch.matmul(
            k_to_end[:, :, idx].transpose(-1, -2), u_eff
        ).to(state_dtype)

    states_all = torch.stack(states_list, dim=2)  # (B, H, N_c, D, D)
    u_eff_all = torch.stack(u_eff_list, dim=2)    # (B, H, N_c, C, D)

    # Parallel output projection across ALL chunks simultaneously
    q_scaled = (qc.to(state_dtype) * exp_g.unsqueeze(-1)).to(mm_dtype)
    qk_gamma = torch.matmul(qc, kc.transpose(-1, -2)) * gamma_inc
    out = torch.matmul(q_scaled, states_all) + torch.matmul(qk_gamma, u_eff_all)

    # Exact zero-matmul prediction error: u_eff = -beta * err => ||err|| = ||u_eff|| / beta
    surp = torch.linalg.vector_norm(u_eff_all.to(state_dtype), dim=-1) / bc.clamp_min(1e-6)

    out = out.view(b, h, t_pad, d)[:, :, :orig_t, :].to(in_dtype)
    surprise = surp.view(b, h, t_pad)[:, :, :orig_t]
    return out, surprise


class ShortCausalConv1d(nn.Module):
    """Strictly causal depthwise Conv1d with SiLU activation (`kernel_size = 4`)."""

    def __init__(self, dim: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.dim = int(dim)
        self.kernel_size = int(kernel_size)
        self.conv = nn.Conv1d(
            in_channels=self.dim,
            out_channels=self.dim,
            kernel_size=self.kernel_size,
            groups=self.dim,
            padding=self.kernel_size - 1,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        t = x.shape[1]
        y = self.conv(x.transpose(1, 2))[:, :, :t].transpose(1, 2)
        return F.silu(y)


class GatedDeltaNetAttention(nn.Module):
    """Gated DeltaNet sequence mixer with causal short conv + L2-norm Q/K + surprise."""

    def __init__(
        self,
        d_model: int = 768,
        n_heads: int = 12,
        head_dim: int = 64,
        conv_kernel_size: int = 4,
        chunk_size: int = 64,
        rms_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.inner_dim = self.n_heads * self.head_dim
        self.chunk_size = int(chunk_size)

        self.q_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.o_proj = nn.Linear(self.inner_dim, d_model, bias=False)

        self.q_conv = ShortCausalConv1d(self.inner_dim, kernel_size=conv_kernel_size)
        self.k_conv = ShortCausalConv1d(self.inner_dim, kernel_size=conv_kernel_size)
        self.v_conv = ShortCausalConv1d(self.inner_dim, kernel_size=conv_kernel_size)

        # Per-head decay gate alpha (init bias +2.0 -> sigmoid ≈ 0.88 retention)
        # and write strength beta (init bias -1.0 -> sigmoid ≈ 0.27 gentle writes)
        self.alpha_proj = nn.Linear(d_model, self.n_heads, bias=True)
        self.beta_proj = nn.Linear(d_model, self.n_heads, bias=True)
        self.o_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

        self.reset_gate_biases()

    def reset_gate_biases(self) -> None:
        nn.init.normal_(self.alpha_proj.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.alpha_proj.bias, 2.0)
        nn.init.normal_(self.beta_proj.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.beta_proj.bias, -1.0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run GatedDeltaNet over `(B, T, D)` -> `(out, normalized_surprise)`.

        `normalized_surprise` has shape `(B, T)` (FP32 dimensionless `||e_t|| / ||v_t||`).
        """
        b, t, _ = x.shape

        q = self.q_conv(self.q_proj(x)).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_conv(self.k_proj(x)).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_conv(self.v_proj(x)).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        # L2-normalize Q and K per head for guaranteed contracting delta updates
        q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
        k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)

        alpha = torch.sigmoid(self.alpha_proj(x).float()).transpose(1, 2)  # (B, H, T)
        beta = torch.sigmoid(self.beta_proj(x).float()).transpose(1, 2)    # (B, H, T)

        out, raw_surp = gated_deltanet_chunkwise(
            q=q, k=k, v=v, alpha=alpha, beta=beta, chunk_size=self.chunk_size
        )

        # Normalize surprise by value norm so it is scale-invariant (dimensionless)
        v_norm = torch.linalg.vector_norm(v.float(), dim=-1).clamp_min(1e-3)  # (B, H, T)
        rel_surp = (raw_surp.float() / v_norm).clamp(0.0, 10.0).mean(dim=1)   # (B, T)

        # Per-head RMSNorm before output projection (standard Gated DeltaNet)
        out = self.o_norm(out)
        out = out.transpose(1, 2).contiguous().view(b, t, self.inner_dim)
        return self.o_proj(out), rel_surp


class GatedDeltaNetBlock(nn.Module):
    """Pre-norm Gated DeltaNet Transformer Block (RMSNorm + DeltaNet + SwiGLU)."""

    def __init__(
        self,
        d_model: int = 768,
        n_heads: int = 12,
        head_dim: int = 64,
        intermediate_size: int = 1792,
        conv_kernel_size: int = 4,
        chunk_size: int = 64,
        rms_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(d_model, eps=rms_norm_eps)
        self.deltanet = GatedDeltaNetAttention(
            d_model=d_model,
            n_heads=n_heads,
            head_dim=head_dim,
            conv_kernel_size=conv_kernel_size,
            chunk_size=chunk_size,
            rms_norm_eps=rms_norm_eps,
        )
        self.post_attention_layernorm = RMSNorm(d_model, eps=rms_norm_eps)
        self.mlp = SwiGLU(d_model, intermediate_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Dense forward returning `(x_out, rel_surprise)`."""
        delta_out, surp = self.deltanet(self.input_layernorm(x))
        x = x + delta_out
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, surp
