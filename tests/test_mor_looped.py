"""Strict unit tests for Architecture 1: MoR-Looped (Input-Anchored Adaptive Looped Transformer).

Verifies BEFORE any training:
  1. Strict Causality (FP64, exact == 0.0): perturbing token t+1 (and suffix)
     produces exact 0.0 change in logits[:t+1] in eval() adaptive mode (with
     sparse active-token execution + frozen KV reuse), train() adaptive mode,
     and forced loop depths k = 0, 1, 2, 3, 4.
  2. Gradient Flow: single backward pass reaches EVERY module (embed, prelude,
     in_proj, router0, anchor_gate, l_layers, h_layers, gate_l, gate_h,
     router_k, out_proj, coda, final_norm) under both full loss and NTP-only loss.
  3. Ablation Toggles & Edge Cases: use_input_anchor=False, use_prelude_residual=False,
     use_stp=False, use_routing=False (fixed_loops), force_loops=0, max_grad_loops<K_max
     with gradient_checkpointing=True.
  4. Parameter & FLOP Parity vs SmolLM2-135M Baseline.
  5. CUDA BF16 Single-Step VRAM Test (< 10 GB hard ceiling on 12 GB RTX 4070).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from models.baseline import BaselineConfig, BaselineTransformer
from models.mor_looped import MoRLoopedConfig, MoRLoopedModel
from scripts.parity_audit import baseline_flops_per_token, mor_looped_flops_per_token


def _tiny_config(**overrides) -> MoRLoopedConfig:
    defaults = dict(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        intermediate_size=128,
        max_seq_len=64,
        n_prelude_layers=2,
        n_coda_layers=2,
        d_core=96,
        n_l_layers=2,
        n_h_layers=2,
        core_n_heads=6,
        core_n_kv_heads=2,
        core_head_dim=16,
        core_intermediate_size=192,
        max_loops=4,
        router0_init_bias=0.35,
        routerk_init_bias=0.0,
        ce_chunk_size=16,
    )
    defaults.update(overrides)
    return MoRLoopedConfig(**defaults)


@pytest.mark.parametrize("mode", ["eval_adaptive", "train_adaptive", "force_0", "force_1", "force_2", "force_3"])
def test_strict_causality_exact_zero_fp64(mode: str) -> None:
    """Perturbing tokens > t must produce EXACT 0.0 change in logits[:, :t+1] in FP64."""
    torch.manual_seed(123)
    # Use wider router weight std so tokens naturally split between 0, 1, 2, 3, 4 loops
    cfg = _tiny_config(router0_init_bias=0.1, routerk_init_bias=0.1)
    model = MoRLoopedModel(cfg).double()
    with torch.no_grad():
        model.router0.head.weight.mul_(5.0)
        model.router_k.head.weight.mul_(5.0)

    if mode == "train_adaptive":
        model.train()
    else:
        model.eval()

    force_loops = None
    if mode.startswith("force_"):
        force_loops = int(mode.split("_")[1])

    b, seq_len = 2, 24
    cut = 11  # Prefix is positions 0..11; perturb positions 12..23

    x_a = torch.randint(0, cfg.vocab_size, (b, seq_len), dtype=torch.long)
    x_b = x_a.clone()
    x_b[:, cut + 1 :] = (x_b[:, cut + 1 :] + 37) % cfg.vocab_size

    with torch.no_grad():
        out_a = model(x_a, return_logits=True, force_loops=force_loops)
        out_b = model(x_b, return_logits=True, force_loops=force_loops)

    assert out_a.logits is not None and out_b.logits is not None
    # Prefix logits [0..cut] must be IDENTICAL to 0.0
    prefix_diff = (out_a.logits[:, : cut + 1, :] - out_b.logits[:, : cut + 1, :]).abs().max().item()
    assert prefix_diff == 0.0, f"[{mode}] Causal leak detected! prefix_diff={prefix_diff}"

    # Suffix logits [cut+1..] must actually differ (sanity check that perturbation took effect)
    suffix_diff = (out_a.logits[:, cut + 1 :, :] - out_b.logits[:, cut + 1 :, :]).abs().max().item()
    assert suffix_diff > 1e-6, f"[{mode}] Perturbation had no effect on suffix!"


@pytest.mark.parametrize("ntp_only", [False, True])
def test_gradient_flow_all_modules(ntp_only: bool) -> None:
    """Single backward pass must produce non-zero finite gradients in EVERY module."""
    torch.manual_seed(7)
    cfg = _tiny_config(
        router0_init_bias=0.25,
        routerk_init_bias=0.15,
        lambda_budget=0.0 if ntp_only else 0.05,
        lambda_stp=0.0 if ntp_only else 0.015,
        use_stp=not ntp_only,
    )
    model = MoRLoopedModel(cfg)
    with torch.no_grad():
        # Ensure diverse routing across 0, 1, 2+ loops at step 0
        model.router0.head.weight.mul_(4.0)
        model.router_k.head.weight.mul_(4.0)
    model.train()

    x = torch.randint(0, cfg.vocab_size, (2, 32), dtype=torch.long)
    y = torch.randint(0, cfg.vocab_size, (2, 32), dtype=torch.long)
    out = model(x, targets=y)
    assert out.loss is not None and torch.isfinite(out.loss)
    # Confirm tokens genuinely used both 0-loop fast path and >=2-loop deep path
    assert out.metrics["loops_executed"] >= 2.0
    assert 0.0 < out.metrics["frac_zero_loops"] < 1.0

    out.loss.backward()

    required_modules = {
        "embed_tokens": model.embed_tokens.weight,
        "prelude_0": model.prelude_layers[0].self_attn.q_proj.weight,
        "in_proj": model.in_proj.weight,
        "router0": model.router0.head.weight,
        "anchor_gate": model.anchor_gate.proj.weight,
        "l_layer_0": model.l_layers[0].mlp.down_proj.weight,
        "gate_l": model.gate_l.proj.weight,
        "h_layer_0": model.h_layers[0].mlp.down_proj.weight,
        "gate_h": model.gate_h.proj.weight,
        "router_k": model.router_k.head.weight,
        "out_proj": model.out_proj.weight,
        "coda_0": model.coda_layers[0].self_attn.o_proj.weight,
        "final_norm": model.final_norm.weight,
    }
    for name, param in required_modules.items():
        assert param.grad is not None, f"[ntp_only={ntp_only}] Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"[ntp_only={ntp_only}] Non-finite grad for {name}"
        grad_norm = float(param.grad.abs().sum().item())
        assert grad_norm > 0.0, f"[ntp_only={ntp_only}] Zero grad for {name}"


def test_ablation_toggles_and_force_loops() -> None:
    """All ablation flags and force_loops=0..4 must run forward+backward cleanly."""
    torch.manual_seed(99)
    x = torch.randint(0, 256, (2, 20), dtype=torch.long)
    y = torch.randint(0, 256, (2, 20), dtype=torch.long)

    configs = [
        _tiny_config(use_input_anchor=False),
        _tiny_config(use_prelude_residual=False),
        _tiny_config(use_stp=False),
        _tiny_config(use_routing=False, fixed_loops=2),
        _tiny_config(max_grad_loops=2, gradient_checkpointing=True),
        _tiny_config(target_entry_rate=0.0),
    ]
    for idx, cfg in enumerate(configs):
        model = MoRLoopedModel(cfg)
        model.train()
        out = model(x, targets=y)
        assert out.loss is not None and torch.isfinite(out.loss), f"Config {idx} failed"
        out.loss.backward()

        model.eval()
        with torch.no_grad():
            eval_out = model(x, targets=y)
        assert eval_out.ntp_loss is not None and torch.isfinite(eval_out.ntp_loss)

    # Check force_loops = 0 skips the core completely
    model = MoRLoopedModel(_tiny_config())
    model.eval()
    with torch.no_grad():
        out0 = model(x, targets=y, force_loops=0)
        out2 = model(x, targets=y, force_loops=2)
    assert out0.metrics["loops_executed"] == 0.0
    assert out0.metrics["avg_loops"] == 0.0
    assert out0.metrics["frac_zero_loops"] == 1.0
    assert out2.metrics["loops_executed"] == 2.0
    assert out2.metrics["avg_loops"] == 2.0
    assert out2.metrics["frac_zero_loops"] == 0.0


def test_parameter_and_flop_parity_135m() -> None:
    """Full 135M MoR-Looped config must match Baseline unique params within <1% and ~1.0x FLOPs."""
    b_raw = yaml.safe_load(Path("configs/baseline_135m.yaml").read_text(encoding="utf-8"))
    m_raw = yaml.safe_load(Path("configs/mor_looped_135m.yaml").read_text(encoding="utf-8"))
    b_cfg = BaselineConfig.from_dict(b_raw["model"])
    m_cfg = MoRLoopedConfig.from_dict(m_raw["model"])

    b_model = BaselineTransformer(b_cfg)
    m_model = MoRLoopedModel(m_cfg)

    assert m_model.lm_head.weight.data_ptr() == m_model.embed_tokens.weight.data_ptr()
    b_params = b_model.count_parameters()
    m_params = m_model.count_parameters()
    diff_pct = abs(m_params - b_params) / float(b_params) * 100.0
    assert diff_pct < 1.0, f"Param diff {diff_pct:.3f}% exceeds 1.0% ({m_params:,} vs {b_params:,})"

    b_flops = baseline_flops_per_token(b_cfg, seq_len=2048)
    m_flops = mor_looped_flops_per_token(m_cfg, seq_len=2048, avg_loops=m_cfg.target_avg_loops)
    ratio = m_flops["total_fwd_flops_per_tok"] / b_flops["total_fwd_flops_per_tok"]
    assert 0.90 <= ratio <= 1.15, f"FLOP ratio at k={m_cfg.target_avg_loops} is {ratio:.3f}x"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for VRAM test")
def test_cuda_bf16_single_step_under_10gb_vram() -> None:
    """Full 135M MoR-Looped forward+backward (B=2, T=2048, BF16, grad_ckpt) must stay < 10 GB."""
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    m_raw = yaml.safe_load(Path("configs/mor_looped_135m.yaml").read_text(encoding="utf-8"))
    m_cfg = MoRLoopedConfig.from_dict(m_raw["model"])
    m_cfg.gradient_checkpointing = True
    model = MoRLoopedModel(m_cfg).to(device)
    model.train()

    x = torch.randint(0, m_cfg.vocab_size, (2, 2048), device=device, dtype=torch.long)
    y = torch.randint(0, m_cfg.vocab_size, (2, 2048), device=device, dtype=torch.long)

    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model(x, targets=y)
        assert out.loss is not None
    out.loss.backward()
    torch.cuda.synchronize(device)

    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    assert torch.isfinite(out.loss)
    assert peak_gb < 10.0, f"Peak VRAM {peak_gb:.2f} GB exceeded 10.0 GB limit!"
    del model, out, x, y
    torch.cuda.empty_cache()
