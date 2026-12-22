r"""Parameter & FLOP Parity Audit: Model A (Baseline 135M) vs Model B (Causal-SLM 135M).

Computes:
  1. Exact unique parameter breakdown by module (respecting tied embeddings).
  2. Exact analytical forward FLOPs/token at seq_len=2048 (all linear GEMMs + causal
     attention QK^T and AV matmuls, including LM head), evaluated across compression
     ratios R in {2.0, 2.5, 3.0, 4.0} and loop depths k in {1, 2, 2.5, 3, 4}.
  3. Reports exact parameter delta (%) and FLOP ratio vs Baseline so both models are
     verified fair competitors before launching multi-hour pretraining runs.

Usage:
    .\.venv\Scripts\python.exe scripts/parity_audit.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

# Allow running directly as `python scripts/parity_audit.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.baseline import BaselineConfig, BaselineTransformer
from models.causal_slm import CausalSLM, CausalSLMConfig
from models.delta_mor import DeltaMoRConfig, DeltaMoRModel
from models.mor_looped import MoRLoopedConfig, MoRLoopedModel


def _transformer_block_flops_per_pos(
    d_model: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    intermediate_size: int,
    seq_len: float,
    moe_top_k: int = 0,
    moe_num_experts: int = 0,
    moe_intermediate_size: int = 0,
) -> float:
    """Analytical forward FLOPs per sequence position for one causal TransformerBlock.

    Counts 2 * M * N * K per GEMM:
      - Q/K/V/O projections: 2 * d * (n_h*hd + 2*n_kv*hd + n_h*hd)
      - Causal attention QK^T + AV: 2 * 2 * (seq_len / 2) * n_h * hd = 2 * seq_len * n_h * hd
      - SwiGLU FFN (3 GEMMs: gate, up, down): 2 * 3 * d * intermediate_size
        (or top_k * 3 * d * moe_intermediate_size + router GEMM when MoE is active)
    """
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    attn_proj = 2.0 * d_model * (q_dim + 2.0 * kv_dim + q_dim)
    # Causal attention computes ~half the (seq_len x seq_len) matrix
    attn_sdpa = 2.0 * seq_len * q_dim
    if moe_top_k > 0:
        router = 2.0 * d_model * moe_num_experts
        ffn = router + moe_top_k * (6.0 * d_model * moe_intermediate_size)
    else:
        ffn = 6.0 * d_model * intermediate_size
    return attn_proj + attn_sdpa + ffn


def baseline_flops_per_token(cfg: BaselineConfig, seq_len: int = 2048) -> Dict[str, float]:
    per_layer = _transformer_block_flops_per_pos(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_kv_heads=cfg.n_kv_heads,
        head_dim=cfg.head_dim,
        intermediate_size=cfg.intermediate_size,
        seq_len=float(seq_len),
    )
    transformer_flops = cfg.n_layers * per_layer
    lm_head_flops = 2.0 * cfg.d_model * cfg.vocab_size
    return {
        "transformer_flops_per_tok": transformer_flops,
        "lm_head_flops_per_tok": lm_head_flops,
        "total_fwd_flops_per_tok": transformer_flops + lm_head_flops,
    }


def causal_slm_flops_per_token(
    cfg: CausalSLMConfig,
    seq_len: int = 2048,
    compression_ratio: float = 3.0,
    avg_loops: float = 2.5,
) -> Dict[str, float]:
    r = float(compression_ratio) if cfg.use_dlcm else 1.0
    m_concepts = float(seq_len) / r
    k_slots = float(cfg.n_latent_slots) if cfg.use_latent_slots else 0.0
    core_seq_len = m_concepts + k_slots
    # Each concept-position op amortizes across `seq_len` output tokens as `core_seq_len / seq_len`
    core_pos_per_tok = core_seq_len / float(seq_len)

    # Stage 1: Prelude (token-rate) + Boundary Detector + Disentanglement (concept-rate)
    prelude_layer = _transformer_block_flops_per_pos(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_kv_heads=cfg.n_kv_heads,
        head_dim=cfg.head_dim,
        intermediate_size=cfg.intermediate_size,
        seq_len=float(seq_len),
    )
    prelude_flops = cfg.n_prelude_layers * prelude_layer
    boundary_flops = (
        2.0 * 2.0 * cfg.d_model * cfg.d_boundary if cfg.use_dlcm else 0.0
    )
    disentangle_flops = (1.0 / r) * (
        2.0 * cfg.d_model * (cfg.d_causal + cfg.d_style)
    )
    stage1_flops = prelude_flops + boundary_flops + disentangle_flops

    # Stage 2: Nested Function Engine (concept+slot rate, looped `avg_loops` times)
    l_layer = _transformer_block_flops_per_pos(
        d_model=cfg.d_causal,
        n_heads=cfg.core_n_heads,
        n_kv_heads=cfg.core_n_kv_heads,
        head_dim=cfg.core_head_dim,
        intermediate_size=cfg.core_intermediate_size,
        seq_len=core_seq_len,
        moe_top_k=cfg.moe_top_k if cfg.use_moe else 0,
        moe_num_experts=cfg.moe_num_experts if cfg.use_moe else 0,
        moe_intermediate_size=cfg.moe_intermediate_size if cfg.use_moe else 0,
    )
    h_layer = _transformer_block_flops_per_pos(
        d_model=cfg.d_causal,
        n_heads=cfg.core_n_heads,
        n_kv_heads=cfg.core_n_kv_heads,
        head_dim=cfg.core_head_dim,
        intermediate_size=cfg.core_intermediate_size,
        seq_len=core_seq_len,
    )
    gate_flops = 2.0 * cfg.d_causal * cfg.d_causal
    halt_flops = 2.0 * (cfg.d_causal + 1) if cfg.use_halting else 0.0

    one_outer_loop_per_core_pos = (
        cfg.n_micro_steps * (cfg.n_l_layers * l_layer + gate_flops)
        + (cfg.n_h_layers * h_layer + gate_flops)
        + halt_flops
    )
    stage2_flops = avg_loops * core_pos_per_tok * one_outer_loop_per_core_pos

    # Stage 3: Surface Renderer merge + skip gate + Coda (token-rate) + LM head
    merge_flops = 2.0 * (cfg.d_causal + cfg.d_style) * cfg.d_model
    skip_flops = (
        2.0 * (2.0 * cfg.d_model) * cfg.d_model if cfg.use_verbatim_skip else 0.0
    )
    coda_layer = _transformer_block_flops_per_pos(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_kv_heads=cfg.n_kv_heads,
        head_dim=cfg.head_dim,
        intermediate_size=cfg.intermediate_size,
        seq_len=float(seq_len),
    )
    stage3_flops = merge_flops + skip_flops + cfg.n_coda_layers * coda_layer
    lm_head_flops = 2.0 * cfg.d_model * cfg.vocab_size

    non_emb_flops = stage1_flops + stage2_flops + stage3_flops
    return {
        "stage1_flops_per_tok": stage1_flops,
        "stage2_flops_per_tok": stage2_flops,
        "stage3_flops_per_tok": stage3_flops,
        "transformer_flops_per_tok": non_emb_flops,
        "lm_head_flops_per_tok": lm_head_flops,
        "total_fwd_flops_per_tok": non_emb_flops + lm_head_flops,
    }


def mor_looped_flops_per_token(
    cfg: MoRLoopedConfig,
    seq_len: int = 2048,
    avg_loops: float = 1.05,
) -> Dict[str, float]:
    """Analytical forward FLOPs/token for MoR-Looped at `avg_loops` mean active core passes.

    Accounts for Prelude (4L), in_proj + router0, Core (12L scaled by `avg_loops`,
    plus one-time full-T KV init on 0-loop tokens), anchor_gate + gate_l + gate_h
    + router_k, out_proj, Coda (4L), and tied LM head.
    """
    tok_layer = _transformer_block_flops_per_pos(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_kv_heads=cfg.n_kv_heads,
        head_dim=cfg.head_dim,
        intermediate_size=cfg.intermediate_size,
        seq_len=float(seq_len),
    )
    prelude_flops = cfg.n_prelude_layers * tok_layer
    in_proj_flops = 2.0 * cfg.d_model * cfg.d_core
    router0_flops = 2.0 * cfg.d_core
    stage1_flops = prelude_flops + in_proj_flops + router0_flops

    core_layer = _transformer_block_flops_per_pos(
        d_model=cfg.d_core,
        n_heads=cfg.core_n_heads,
        n_kv_heads=cfg.core_n_kv_heads,
        head_dim=cfg.core_head_dim,
        intermediate_size=cfg.core_intermediate_size,
        seq_len=float(seq_len),
    )
    anchor_flops = 2.0 * (2.0 * cfg.d_core) * cfg.d_core if cfg.use_input_anchor else 0.0
    gate_flops = 2.0 * cfg.d_core * cfg.d_core
    router_k_flops = 2.0 * (cfg.d_core + 1)
    one_core_pass = (
        anchor_flops
        + cfg.n_micro_steps * (cfg.n_l_layers * core_layer + gate_flops)
        + (cfg.n_h_layers * core_layer + gate_flops)
        + router_k_flops
    )
    # Exited 0-loop tokens still project K,V once in loop 1 (2*d_core*(2*n_kv*hd)) per core layer
    kv_init_overhead = (
        max(0.0, 1.0 - float(cfg.target_entry_rate))
        * (cfg.n_l_layers + cfg.n_h_layers)
        * (2.0 * cfg.d_core * (2.0 * cfg.core_n_kv_heads * cfg.core_head_dim))
        if avg_loops > 0.0
        else 0.0
    )
    stage2_flops = float(avg_loops) * one_core_pass + kv_init_overhead

    out_proj_flops = 2.0 * cfg.d_core * cfg.d_model
    coda_flops = cfg.n_coda_layers * tok_layer
    stage3_flops = out_proj_flops + coda_flops
    lm_head_flops = 2.0 * cfg.d_model * cfg.vocab_size

    non_emb_flops = stage1_flops + stage2_flops + stage3_flops
    return {
        "stage1_flops_per_tok": stage1_flops,
        "stage2_flops_per_tok": stage2_flops,
        "stage3_flops_per_tok": stage3_flops,
        "transformer_flops_per_tok": non_emb_flops,
        "lm_head_flops_per_tok": lm_head_flops,
        "total_fwd_flops_per_tok": non_emb_flops + lm_head_flops,
    }


def _deltanet_block_flops_per_pos(
    d_model: int,
    n_heads: int,
    head_dim: int,
    intermediate_size: int,
    chunk_size: int = 64,
    conv_kernel: int = 4,
) -> float:
    """Analytical forward FLOPs/token for one chunkwise GatedDeltaNetBlock."""
    inner = n_heads * head_dim
    # Q/K/V/O + alpha/beta projections + 3 depthwise short convs
    proj = 2.0 * d_model * (4.0 * inner + 2.0 * n_heads)
    conv = 3.0 * 2.0 * inner * conv_kernel
    # Chunkwise WY recurrence per token:
    #   intra-chunk KK^T + QK^T + triangular solve + L_raw@U + QK@U ≈ 2 * n_heads * (2*C*hd + 2*C^2) / 1?
    #   Per token: 2 * n_heads * (3 * hd^2 + 3 * C * hd + C^2)
    scan = 2.0 * n_heads * (3.0 * head_dim * head_dim + 3.0 * chunk_size * head_dim + chunk_size * chunk_size)
    ffn = 6.0 * d_model * intermediate_size
    return proj + conv + scan + ffn


def delta_mor_flops_per_token(
    cfg: DeltaMoRConfig,
    seq_len: int = 2048,
    avg_loops: float = 1.05,
) -> Dict[str, float]:
    """Analytical forward FLOPs/token for Delta-MoR at `avg_loops` active core passes."""
    tok_layer = _transformer_block_flops_per_pos(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_kv_heads=cfg.n_kv_heads,
        head_dim=cfg.head_dim,
        intermediate_size=cfg.intermediate_size,
        seq_len=float(seq_len),
    )
    prelude_flops = cfg.n_prelude_layers * tok_layer
    stage1_flops = prelude_flops + 2.0 * cfg.d_model * cfg.d_core + 2.0 * cfg.d_core

    every_n = max(1, int(cfg.gqa_every_n))
    n_l_gqa = sum(1 for i in range(cfg.n_l_layers) if ((i + 1) % every_n) == 0)
    n_l_dn = cfg.n_l_layers - n_l_gqa
    n_h_gqa = sum(1 for i in range(cfg.n_h_layers) if ((i + 1) % every_n) == 0)
    n_h_dn = cfg.n_h_layers - n_h_gqa

    gqa_layer = _transformer_block_flops_per_pos(
        d_model=cfg.d_core,
        n_heads=cfg.core_n_heads,
        n_kv_heads=cfg.core_n_kv_heads,
        head_dim=cfg.core_head_dim,
        intermediate_size=cfg.core_intermediate_size,
        seq_len=float(seq_len),
    )
    dn_layer = _deltanet_block_flops_per_pos(
        d_model=cfg.d_core,
        n_heads=cfg.core_n_heads,
        head_dim=cfg.core_head_dim,
        intermediate_size=cfg.core_intermediate_size,
        chunk_size=cfg.deltanet_chunk_size,
        conv_kernel=cfg.deltanet_conv_kernel,
    )
    anchor_flops = 2.0 * (2.0 * cfg.d_core) * cfg.d_core if cfg.use_input_anchor else 0.0
    gate_flops = 2.0 * cfg.d_core * cfg.d_core
    router_k_flops = 2.0 * (cfg.d_core + 2)
    one_core_pass = (
        anchor_flops
        + cfg.n_micro_steps * (n_l_dn * dn_layer + n_l_gqa * gqa_layer + gate_flops)
        + (n_h_dn * dn_layer + n_h_gqa * gqa_layer + gate_flops)
        + router_k_flops
    )
    stage2_flops = float(avg_loops) * one_core_pass
    stage3_flops = 2.0 * cfg.d_core * cfg.d_model + cfg.n_coda_layers * tok_layer
    lm_head_flops = 2.0 * cfg.d_model * cfg.vocab_size
    non_emb = stage1_flops + stage2_flops + stage3_flops
    return {
        "stage1_flops_per_tok": stage1_flops,
        "stage2_flops_per_tok": stage2_flops,
        "stage3_flops_per_tok": stage3_flops,
        "transformer_flops_per_tok": non_emb,
        "lm_head_flops_per_tok": lm_head_flops,
        "total_fwd_flops_per_tok": non_emb + lm_head_flops,
    }


def _module_unique_params(module) -> int:
    seen = set()
    total = 0
    for p in module.parameters():
        if p.data_ptr() not in seen:
            seen.add(p.data_ptr())
            total += p.numel()
    return total


def run_audit(
    baseline_cfg_path: Path,
    causal_cfg_path: Path,
    seq_len: int = 2048,
    mor_cfg_path: Optional[Path] = None,
    delta_mor_cfg_path: Optional[Path] = None,
) -> Dict[str, Any]:
    b_raw = yaml.safe_load(baseline_cfg_path.read_text(encoding="utf-8"))
    c_raw = yaml.safe_load(causal_cfg_path.read_text(encoding="utf-8"))
    b_cfg = BaselineConfig.from_dict(b_raw["model"])
    c_cfg = CausalSLMConfig.from_dict(c_raw["model"])

    b_model = BaselineTransformer(b_cfg)
    c_model = CausalSLM(c_cfg)

    b_total = b_model.count_parameters()
    c_total = c_model.count_parameters()
    param_diff_pct = (c_total - b_total) / float(b_total) * 100.0

    b_breakdown = {
        "embed_tied": _module_unique_params(b_model.embed_tokens),
        "layers_30": _module_unique_params(b_model.layers),
        "final_norm": _module_unique_params(b_model.norm),
        "total": b_total,
    }
    c_breakdown = {
        "embed_tied": _module_unique_params(c_model.embed_tokens),
        "stage1_inverse_renderer": _module_unique_params(c_model.inverse_renderer),
        "stage2_looped_engine": _module_unique_params(c_model.looped_engine),
        "stage3_surface_renderer": _module_unique_params(c_model.surface_renderer),
        "total": c_total,
    }

    b_flops = baseline_flops_per_token(b_cfg, seq_len=seq_len)

    grid: List[Dict[str, Any]] = []
    for r in (2.0, 2.5, 3.0, 4.0):
        for k in (1.0, 2.0, 2.5, 3.0, 4.0):
            cf = causal_slm_flops_per_token(
                c_cfg, seq_len=seq_len, compression_ratio=r, avg_loops=k
            )
            grid.append(
                {
                    "R": r,
                    "k": k,
                    "total_fwd_mflops_per_tok": round(
                        cf["total_fwd_flops_per_tok"] / 1e6, 2
                    ),
                    "ratio_vs_baseline": round(
                        cf["total_fwd_flops_per_tok"]
                        / b_flops["total_fwd_flops_per_tok"],
                        3,
                    ),
                    "non_emb_ratio_vs_baseline": round(
                        cf["transformer_flops_per_tok"]
                        / b_flops["transformer_flops_per_tok"],
                        3,
                    ),
                }
            )

    report: Dict[str, Any] = {
        "seq_len": seq_len,
        "baseline_params": b_breakdown,
        "causal_slm_params": c_breakdown,
        "param_diff_pct": round(param_diff_pct, 3),
        "baseline_flops": {
            k: round(v / 1e6, 2) for k, v in b_flops.items()
        },
        "causal_slm_flop_grid": grid,
    }

    if mor_cfg_path is not None and mor_cfg_path.exists():
        m_raw = yaml.safe_load(mor_cfg_path.read_text(encoding="utf-8"))
        m_cfg = MoRLoopedConfig.from_dict(m_raw["model"])
        m_model = MoRLoopedModel(m_cfg)
        m_total = m_model.count_parameters()
        m_diff_pct = (m_total - b_total) / float(b_total) * 100.0
        m_breakdown = {
            "embed_tied": _module_unique_params(m_model.embed_tokens),
            "prelude_4L": _module_unique_params(m_model.prelude_layers)
            + _module_unique_params(m_model.prelude_norm),
            "core_proj_gates_routers": (
                _module_unique_params(m_model.in_proj)
                + _module_unique_params(m_model.out_proj)
                + _module_unique_params(m_model.anchor_gate)
                + _module_unique_params(m_model.gate_l)
                + _module_unique_params(m_model.gate_h)
                + _module_unique_params(m_model.router0)
                + _module_unique_params(m_model.router_k)
                + _module_unique_params(m_model.core_norm_l)
                + _module_unique_params(m_model.core_norm_h)
                + _module_unique_params(m_model.l_out_norm)
                + _module_unique_params(m_model.h_out_norm)
                + _module_unique_params(m_model.gate_norm_l)
                + _module_unique_params(m_model.gate_norm_h)
                + _module_unique_params(m_model.core_out_norm)
            ),
            "core_12L_6L_6H": _module_unique_params(m_model.l_layers)
            + _module_unique_params(m_model.h_layers),
            "coda_4L_and_norm": _module_unique_params(m_model.coda_layers)
            + _module_unique_params(m_model.final_norm),
            "total": m_total,
        }
        mor_grid: List[Dict[str, Any]] = []
        for k in (0.0, 0.8, 1.0, 1.05, 1.2, 1.5, 2.0, 3.0, 4.0):
            mf = mor_looped_flops_per_token(m_cfg, seq_len=seq_len, avg_loops=k)
            mor_grid.append(
                {
                    "k": k,
                    "total_fwd_mflops_per_tok": round(
                        mf["total_fwd_flops_per_tok"] / 1e6, 2
                    ),
                    "ratio_vs_baseline": round(
                        mf["total_fwd_flops_per_tok"]
                        / b_flops["total_fwd_flops_per_tok"],
                        3,
                    ),
                    "non_emb_ratio_vs_baseline": round(
                        mf["transformer_flops_per_tok"]
                        / b_flops["transformer_flops_per_tok"],
                        3,
                    ),
                }
            )
        report["mor_looped_params"] = m_breakdown
        report["mor_looped_param_diff_pct"] = round(m_diff_pct, 3)
        report["mor_looped_flop_grid"] = mor_grid

    if delta_mor_cfg_path is not None and delta_mor_cfg_path.exists():
        d_raw = yaml.safe_load(delta_mor_cfg_path.read_text(encoding="utf-8"))
        d_cfg = DeltaMoRConfig.from_dict(d_raw["model"])
        d_model = DeltaMoRModel(d_cfg)
        d_total = d_model.count_parameters(include_train_only=False)
        d_diff_pct = (d_total - b_total) / float(b_total) * 100.0
        d_breakdown = {
            "embed_tied": _module_unique_params(d_model.embed_tokens),
            "prelude_4L": _module_unique_params(d_model.prelude_layers)
            + _module_unique_params(d_model.prelude_norm),
            "core_proj_gates_routers": (
                _module_unique_params(d_model.in_proj)
                + _module_unique_params(d_model.out_proj)
                + _module_unique_params(d_model.anchor_gate)
                + _module_unique_params(d_model.gate_l)
                + _module_unique_params(d_model.gate_h)
                + _module_unique_params(d_model.router0)
                + _module_unique_params(d_model.router_k)
                + _module_unique_params(d_model.core_norm_l)
                + _module_unique_params(d_model.core_norm_h)
                + _module_unique_params(d_model.l_out_norm)
                + _module_unique_params(d_model.h_out_norm)
                + _module_unique_params(d_model.gate_norm_l)
                + _module_unique_params(d_model.gate_norm_h)
                + _module_unique_params(d_model.core_out_norm)
            ),
            "core_8DN_4GQA": _module_unique_params(d_model.l_layers)
            + _module_unique_params(d_model.h_layers),
            "coda_4L_and_norm": _module_unique_params(d_model.coda_layers)
            + _module_unique_params(d_model.final_norm),
            "train_only_jepa": (
                _module_unique_params(d_model.jepa_aux)
                if d_model.jepa_aux is not None
                else 0
            ),
            "total": d_total,
        }
        dm_grid: List[Dict[str, Any]] = []
        for k in (0.0, 0.8, 1.0, 1.05, 1.2, 1.5, 2.0):
            df = delta_mor_flops_per_token(d_cfg, seq_len=seq_len, avg_loops=k)
            dm_grid.append(
                {
                    "k": k,
                    "total_fwd_mflops_per_tok": round(
                        df["total_fwd_flops_per_tok"] / 1e6, 2
                    ),
                    "ratio_vs_baseline": round(
                        df["total_fwd_flops_per_tok"]
                        / b_flops["total_fwd_flops_per_tok"],
                        3,
                    ),
                    "non_emb_ratio_vs_baseline": round(
                        df["transformer_flops_per_tok"]
                        / b_flops["transformer_flops_per_tok"],
                        3,
                    ),
                }
            )
        report["delta_mor_params"] = d_breakdown
        report["delta_mor_param_diff_pct"] = round(d_diff_pct, 3)
        report["delta_mor_flop_grid"] = dm_grid

    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Parameter & FLOP Parity Audit")
    parser.add_argument(
        "--baseline_config",
        type=Path,
        default=Path("configs/baseline_135m.yaml"),
    )
    parser.add_argument(
        "--causal_config",
        type=Path,
        default=Path("configs/causal_slm_135m.yaml"),
    )
    parser.add_argument(
        "--mor_config",
        type=Path,
        default=Path("configs/mor_looped_135m.yaml"),
    )
    parser.add_argument(
        "--delta_mor_config",
        type=Path,
        default=Path("configs/delta_mor_135m.yaml"),
    )
    parser.add_argument("--seq_len", type=int, default=2048)
    parser.add_argument("--out_json", type=Path, default=None)
    args = parser.parse_args(argv)

    report = run_audit(
        args.baseline_config,
        args.causal_config,
        seq_len=args.seq_len,
        mor_cfg_path=args.mor_config,
        delta_mor_cfg_path=args.delta_mor_config,
    )

    print("=== Parameter Parity Audit ===")
    print(f"Baseline (Model A):   {report['baseline_params']['total']:>13,d} params")
    for k, v in report["baseline_params"].items():
        if k != "total":
            print(f"  - {k:24s}: {v:>12,d}")
    print(f"Causal-SLM (Model B): {report['causal_slm_params']['total']:>13,d} params "
          f"({report['param_diff_pct']:+.3f}% vs Baseline)")
    for k, v in report["causal_slm_params"].items():
        if k != "total":
            print(f"  - {k:24s}: {v:>12,d}")
    if "mor_looped_params" in report:
        print(
            f"MoR-Looped (Arch 1):  {report['mor_looped_params']['total']:>13,d} params "
            f"({report['mor_looped_param_diff_pct']:+.3f}% vs Baseline)"
        )
        for k, v in report["mor_looped_params"].items():
            if k != "total":
                print(f"  - {k:24s}: {v:>12,d}")
    if "delta_mor_params" in report:
        print(
            f"Delta-MoR (Arch 2):   {report['delta_mor_params']['total']:>13,d} params "
            f"({report['delta_mor_param_diff_pct']:+.3f}% vs Baseline, excl. train-only JEPA)"
        )
        for k, v in report["delta_mor_params"].items():
            if k != "total":
                print(f"  - {k:24s}: {v:>12,d}")

    print(f"\n=== Analytical Forward FLOPs/Token (seq_len={args.seq_len}) ===")
    bf = report["baseline_flops"]
    print(
        f"Baseline (Model A): total={bf['total_fwd_flops_per_tok']:.2f} MFLOPs/tok "
        f"(transformer={bf['transformer_flops_per_tok']:.2f}, lm_head={bf['lm_head_flops_per_tok']:.2f})"
    )
    print("\nCausal-SLM (Model B) FLOPs/tok across Compression Ratio R & Avg Loops k:")
    print(f"{'R':>5s} | {'k':>5s} | {'MFLOPs/tok':>11s} | {'Total vs Base':>13s} | {'Core vs Base':>12s}")
    print("-" * 58)
    for row in report["causal_slm_flop_grid"]:
        print(
            f"{row['R']:5.1f} | {row['k']:5.1f} | {row['total_fwd_mflops_per_tok']:11.2f} | "
            f"{row['ratio_vs_baseline']:12.3f}x | {row['non_emb_ratio_vs_baseline']:11.3f}x"
        )

    if "mor_looped_flop_grid" in report:
        print("\nMoR-Looped (Arch 1) FLOPs/tok across Avg Active Core Loops k:")
        print(f"{'k':>6s} | {'MFLOPs/tok':>11s} | {'Total vs Base':>13s} | {'Core vs Base':>12s}")
        print("-" * 52)
        for row in report["mor_looped_flop_grid"]:
            print(
                f"{row['k']:6.2f} | {row['total_fwd_mflops_per_tok']:11.2f} | "
                f"{row['ratio_vs_baseline']:12.3f}x | {row['non_emb_ratio_vs_baseline']:11.3f}x"
            )
    if "delta_mor_flop_grid" in report:
        print("\nDelta-MoR (Arch 2) FLOPs/tok across Avg Active Core Loops k:")
        print(f"{'k':>6s} | {'MFLOPs/tok':>11s} | {'Total vs Base':>13s} | {'Core vs Base':>12s}")
        print("-" * 52)
        for row in report["delta_mor_flop_grid"]:
            print(
                f"{row['k']:6.2f} | {row['total_fwd_mflops_per_tok']:11.2f} | "
                f"{row['ratio_vs_baseline']:12.3f}x | {row['non_emb_ratio_vs_baseline']:11.3f}x"
            )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved audit report to {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
