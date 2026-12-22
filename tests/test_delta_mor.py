"""Strict unit tests for Architecture 2: Delta-MoR (Hybrid Gated-DeltaNet + GQA + JEPA).

Verifies BEFORE any training:
  1. Chunkwise WY-representation GatedDeltaNet matches exact step-by-step
     recurrence (outputs, surprise ||e_t||, AND backward gradients) to <1e-10 in FP64.
  2. Strict Causality (FP64, exact == 0.0): perturbing token t+1 (mid-chunk and
     suffix) produces exact 0.0 change in logits[:t+1] across eval_adaptive,
     train_adaptive, and forced loop depths k = 0, 1, 2, 3.
  3. Gradient Flow: single backward pass reaches EVERY module (embed, prelude,
     in_proj, router0, anchor_gate, DeltaNet q/k/v/o/alpha/beta/conv, GQA,
     gate_l, gate_h, router_k, out_proj, coda, final_norm, JEPA predictor).
  4. JEPA EMA update & zero inference overhead.
  5. Ablation Toggles, Parameter Parity (<1%), and CUDA BF16 < 10 GB VRAM.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml

from models.baseline import BaselineConfig, BaselineTransformer
from models.delta_mor import DeltaMoRConfig, DeltaMoRModel
from models.gated_deltanet import (
    GatedDeltaNetBlock,
    gated_deltanet_chunkwise,
    gated_deltanet_recurrent_ref,
)


def _tiny_config(**overrides) -> DeltaMoRConfig:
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
        n_l_layers=3,   # [DeltaNet, DeltaNet, GQA]
        n_h_layers=3,   # [DeltaNet, DeltaNet, GQA]
        core_n_heads=6,
        core_n_kv_heads=2,
        core_head_dim=16,
        core_intermediate_size=160,
        gqa_every_n=3,
        deltanet_conv_kernel=4,
        deltanet_chunk_size=8,
        max_loops=4,
        router0_init_bias=0.2,
        routerk_init_bias=0.1,
        jepa_predictor_hidden=48,
        ce_chunk_size=16,
    )
    defaults.update(overrides)
    return DeltaMoRConfig(**defaults)


def test_deltanet_chunkwise_matches_recurrent_ref_fp64() -> None:
    """Chunkwise WY scan must match step-by-step recurrence in forward AND backward."""
    torch.manual_seed(42)
    b, h, t, d = 2, 3, 27, 16  # 27 is intentionally not divisible by chunk_size=8

    q_base = F.normalize(torch.randn(b, h, t, d, dtype=torch.float64), dim=-1)
    k_base = F.normalize(torch.randn(b, h, t, d, dtype=torch.float64), dim=-1)
    v_base = torch.randn(b, h, t, d, dtype=torch.float64) * 0.5
    a_base = torch.sigmoid(torch.randn(b, h, t, dtype=torch.float64) + 1.5)
    b_base = torch.sigmoid(torch.randn(b, h, t, dtype=torch.float64) - 0.5)

    # Reference sequential recurrence
    q1 = q_base.clone().requires_grad_(True)
    k1 = k_base.clone().requires_grad_(True)
    v1 = v_base.clone().requires_grad_(True)
    a1 = a_base.clone().requires_grad_(True)
    b1 = b_base.clone().requires_grad_(True)
    out_ref, surp_ref = gated_deltanet_recurrent_ref(q1, k1, v1, a1, b1)
    loss_ref = (out_ref.pow(2).sum() + 0.1 * surp_ref.sum())
    loss_ref.backward()

    # Chunkwise parallel WY scan
    q2 = q_base.clone().requires_grad_(True)
    k2 = k_base.clone().requires_grad_(True)
    v2 = v_base.clone().requires_grad_(True)
    a2 = a_base.clone().requires_grad_(True)
    b2 = b_base.clone().requires_grad_(True)
    out_chk, surp_chk = gated_deltanet_chunkwise(q2, k2, v2, a2, b2, chunk_size=8)
    loss_chk = (out_chk.pow(2).sum() + 0.1 * surp_chk.sum())
    loss_chk.backward()

    assert (out_ref - out_chk).abs().max().item() < 1e-11
    assert (surp_ref - surp_chk).abs().max().item() < 1e-11
    for name, g1, g2 in [
        ("q", q1.grad, q2.grad),
        ("k", k1.grad, k2.grad),
        ("v", v1.grad, v2.grad),
        ("alpha", a1.grad, a2.grad),
        ("beta", b1.grad, b2.grad),
    ]:
        assert g1 is not None and g2 is not None
        diff = (g1 - g2).abs().max().item()
        assert diff < 1e-10, f"Grad mismatch for {name}: {diff}"


@pytest.mark.parametrize("mode", ["eval_adaptive", "train_adaptive", "force_0", "force_1", "force_2", "force_3"])
def test_strict_causality_exact_zero_fp64(mode: str) -> None:
    """Perturbing tokens > t (mid-chunk!) must produce EXACT 0.0 change in logits[:t+1]."""
    torch.manual_seed(123)
    cfg = _tiny_config(router0_init_bias=0.1, routerk_init_bias=0.1, deltanet_chunk_size=8)
    model = DeltaMoRModel(cfg).double()
    with torch.no_grad():
        model.router0.head.weight.mul_(5.0)
        model.router_k.head.weight.mul_(5.0)

    if mode == "train_adaptive":
        model.train()
    else:
        model.eval()

    force_loops = int(mode.split("_")[1]) if mode.startswith("force_") else None

    b, seq_len = 2, 24
    cut = 11  # Mid-chunk of chunk 1 (indices 8..15)

    x_a = torch.randint(0, cfg.vocab_size, (b, seq_len), dtype=torch.long)
    x_b = x_a.clone()
    x_b[:, cut + 1 :] = (x_b[:, cut + 1 :] + 37) % cfg.vocab_size

    with torch.no_grad():
        out_a = model(x_a, return_logits=True, force_loops=force_loops)
        out_b = model(x_b, return_logits=True, force_loops=force_loops)

    assert out_a.logits is not None and out_b.logits is not None
    prefix_diff = (out_a.logits[:, : cut + 1, :] - out_b.logits[:, : cut + 1, :]).abs().max().item()
    assert prefix_diff == 0.0, f"[{mode}] Causal leak detected! prefix_diff={prefix_diff}"

    suffix_diff = (out_a.logits[:, cut + 1 :, :] - out_b.logits[:, cut + 1 :, :]).abs().max().item()
    assert suffix_diff > 1e-6, f"[{mode}] Perturbation had no effect on suffix!"


@pytest.mark.parametrize("ntp_only", [False, True])
def test_gradient_flow_all_modules_and_ema(ntp_only: bool) -> None:
    """Single backward pass must reach every Delta-MoR module and EMA must update cleanly."""
    torch.manual_seed(7)
    cfg = _tiny_config(
        router0_init_bias=0.25,
        routerk_init_bias=0.15,
        lambda_budget=0.0 if ntp_only else 0.05,
        lambda_stp=0.0 if ntp_only else 0.01,
        lambda_jepa=0.0 if ntp_only else 0.02,
        use_stp=not ntp_only,
        use_jepa_aux=not ntp_only,
    )
    model = DeltaMoRModel(cfg)
    with torch.no_grad():
        model.router0.head.weight.mul_(4.0)
        model.router_k.head.weight.mul_(4.0)
    model.train()

    x = torch.randint(0, cfg.vocab_size, (2, 32), dtype=torch.long)
    y = torch.randint(0, cfg.vocab_size, (2, 32), dtype=torch.long)
    out = model(x, targets=y)
    assert out.loss is not None and torch.isfinite(out.loss)
    assert out.metrics["loops_executed"] >= 2.0
    assert 0.0 < out.metrics["frac_zero_loops"] < 1.0
    assert out.metrics["delta_surprise"] > 0.0

    out.loss.backward()

    dn0 = model.l_layers[0]
    gqa0 = model.l_layers[2]
    assert isinstance(dn0, GatedDeltaNetBlock)

    required = {
        "embed_tokens": model.embed_tokens.weight,
        "prelude_0": model.prelude_layers[0].self_attn.q_proj.weight,
        "in_proj": model.in_proj.weight,
        "router0": model.router0.head.weight,
        "anchor_gate": model.anchor_gate.proj.weight,
        "dn_q": dn0.deltanet.q_proj.weight,
        "dn_k": dn0.deltanet.k_proj.weight,
        "dn_v": dn0.deltanet.v_proj.weight,
        "dn_o": dn0.deltanet.o_proj.weight,
        "dn_alpha": dn0.deltanet.alpha_proj.weight,
        "dn_beta": dn0.deltanet.beta_proj.weight,
        "dn_conv": dn0.deltanet.q_conv.conv.weight,
        "dn_mlp": dn0.mlp.down_proj.weight,
        "gqa_q": gqa0.self_attn.q_proj.weight,
        "gate_l": model.gate_l.proj.weight,
        "gate_h": model.gate_h.proj.weight,
        "router_k": model.router_k.head.weight,
        "out_proj": model.out_proj.weight,
        "coda_0": model.coda_layers[0].self_attn.o_proj.weight,
        "final_norm": model.final_norm.weight,
    }
    if not ntp_only:
        assert model.jepa_aux is not None
        assert not model.jepa_aux.ema_proj.weight.requires_grad
        required["jepa_pred_in"] = model.jepa_aux.predictor_in.weight
        required["jepa_head_0"] = model.jepa_aux.predictor_heads[0].weight

    for name, p in required.items():
        assert p.grad is not None, f"[ntp_only={ntp_only}] Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"[ntp_only={ntp_only}] Non-finite grad for {name}"
        assert float(p.grad.abs().sum().item()) > 0.0, f"[ntp_only={ntp_only}] Zero grad for {name}"

    if not ntp_only and model.jepa_aux is not None:
        ema_before = model.jepa_aux.ema_proj.weight.clone()
        with torch.no_grad():
            model.out_proj.weight.add_(0.1)
        model.update_ema()
        assert (model.jepa_aux.ema_proj.weight - ema_before).abs().max().item() > 0.0


def test_ablation_toggles_and_force_loops() -> None:
    torch.manual_seed(99)
    x = torch.randint(0, 256, (2, 20), dtype=torch.long)
    y = torch.randint(0, 256, (2, 20), dtype=torch.long)

    configs = [
        _tiny_config(use_jepa_aux=False),
        _tiny_config(use_surprise_routing=False),
        _tiny_config(use_input_anchor=False),
        _tiny_config(use_routing=False, fixed_loops=2),
        _tiny_config(max_grad_loops=2, gradient_checkpointing=True),
    ]
    for idx, cfg in enumerate(configs):
        model = DeltaMoRModel(cfg)
        model.train()
        out = model(x, targets=y)
        assert out.loss is not None and torch.isfinite(out.loss), f"Config {idx} failed"
        out.loss.backward()

        model.eval()
        with torch.no_grad():
            eval_out = model(x, targets=y)
        assert eval_out.ntp_loss is not None and torch.isfinite(eval_out.ntp_loss)
        # JEPA loss must be zero / skipped at eval
        assert "jepa_loss" not in eval_out.metrics

    model = DeltaMoRModel(_tiny_config())
    model.eval()
    with torch.no_grad():
        out0 = model(x, targets=y, force_loops=0)
        out2 = model(x, targets=y, force_loops=2)
    assert out0.metrics["loops_executed"] == 0.0
    assert out0.metrics["frac_zero_loops"] == 1.0
    assert out2.metrics["loops_executed"] == 2.0


def test_parameter_parity_135m() -> None:
    b_raw = yaml.safe_load(Path("configs/baseline_135m.yaml").read_text(encoding="utf-8"))
    d_raw = yaml.safe_load(Path("configs/delta_mor_135m.yaml").read_text(encoding="utf-8"))
    b_model = BaselineTransformer(BaselineConfig.from_dict(b_raw["model"]))
    d_model = DeltaMoRModel(DeltaMoRConfig.from_dict(d_raw["model"]))

    assert d_model.lm_head.weight.data_ptr() == d_model.embed_tokens.weight.data_ptr()
    # Verify exact 8 DeltaNet + 4 GQA core composition
    core = list(d_model.l_layers) + list(d_model.h_layers)
    n_dn = sum(isinstance(m, GatedDeltaNetBlock) for m in core)
    assert n_dn == 8 and len(core) - n_dn == 4

    b_params = b_model.count_parameters()
    d_params = d_model.count_parameters(include_train_only=False)
    diff_pct = abs(d_params - b_params) / float(b_params) * 100.0
    assert diff_pct < 1.0, f"Param diff {diff_pct:.3f}% exceeds 1.0% ({d_params:,} vs {b_params:,})"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for VRAM test")
def test_cuda_bf16_single_step_under_10gb_vram() -> None:
    """Full 135M Delta-MoR (B=2, T=2048, BF16, grad_ckpt) must stay strictly < 10 GB."""
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    d_raw = yaml.safe_load(Path("configs/delta_mor_135m.yaml").read_text(encoding="utf-8"))
    d_cfg = DeltaMoRConfig.from_dict(d_raw["model"])
    d_cfg.gradient_checkpointing = True
    model = DeltaMoRModel(d_cfg).to(device)
    model.train()

    x = torch.randint(0, d_cfg.vocab_size, (2, 2048), device=device, dtype=torch.long)
    y = torch.randint(0, d_cfg.vocab_size, (2, 2048), device=device, dtype=torch.long)

    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model(x, targets=y)
        assert out.loss is not None
    out.loss.backward()
    model.update_ema()
    torch.cuda.synchronize(device)

    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    assert torch.isfinite(out.loss)
    assert peak_gb < 10.0, f"Peak VRAM {peak_gb:.2f} GB exceeded 10.0 GB limit!"
    del model, out, x, y
    torch.cuda.empty_cache()
