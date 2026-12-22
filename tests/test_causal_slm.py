"""Strict unit tests for Step 3: Causal-SLM (Model B) before any training.

Tests required by operational rules:
  1. Strict Causality Test: perturbing token t+1 changes logits at positions <= t by 0.0
     (tested in eval & train modes, mid-span DLCM positions, dynamic ACT halting,
     multi-loop forced depth, latent variable slots, and MoE).
  2. Gradient Flow Test: single backward pass delivers non-zero, finite gradients to
     DLCM boundary detector (STE W_q/W_k), zero-init recurrent gates (H & L),
     halting head, latent slots, Z_causal & Z_style projections, and Verbatim Skip
     — verified BOTH with full composite loss AND with NTP loss alone!
  3. Ablation Toggle Test: forward + backward passes work cleanly with every config
     flag toggled on/off (no_dlcm, no_stp, no_verbatim_skip, no_latent_slots,
     no_halting, fixed_loops, use_moe, n_micro_steps=2, one_step_grad=False).
  4. Full 135M Parameter Parity & CUDA <10 GB Peak VRAM check (no training run).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest
import torch
import yaml

from losses.aux_losses import act_ponder_loss
from models.baseline import BaselineConfig, BaselineTransformer
from models.causal_slm import CausalSLM, CausalSLMConfig


def _tiny_cfg(**overrides: Any) -> CausalSLMConfig:
    base: Dict[str, Any] = dict(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        intermediate_size=128,
        max_seq_len=64,
        n_prelude_layers=2,
        d_boundary=32,
        d_causal=64,
        d_style=32,
        use_dlcm=True,
        gumbel_tau=1.0,
        use_gumbel_train=True,
        target_compression_ratio=3.0,
        n_h_layers=2,
        n_l_layers=2,
        core_n_heads=4,
        core_n_kv_heads=2,
        core_head_dim=16,
        core_intermediate_size=128,
        n_latent_slots=4,
        use_latent_slots=True,
        n_micro_steps=1,
        max_loops=4,
        fixed_loops=0,
        use_halting=True,
        gate_init_bias=-4.0,
        one_step_grad=True,
        use_moe=False,
        moe_num_experts=4,
        moe_top_k=2,
        moe_intermediate_size=64,
        n_coda_layers=2,
        use_verbatim_skip=True,
        use_stp=True,
        lambda_stp=0.02,
        lambda_comp=0.05,
        lambda_halt=0.01,
        lambda_moe=0.01,
        lambda_ortho=0.001,
        ce_chunk_size=32,
    )
    base.update(overrides)
    return CausalSLMConfig(**base)


@pytest.mark.parametrize(
    "name,overrides",
    [
        ("full_dlcm_adaptive_halting", {}),
        ("full_dlcm_forced_3_loops", {"fixed_loops": 3}),
        ("full_dlcm_n_micro_2", {"n_micro_steps": 2, "fixed_loops": 2}),
        ("full_dlcm_moe", {"use_moe": True, "fixed_loops": 2}),
        ("no_dlcm_1to1", {"use_dlcm": False, "fixed_loops": 2}),
        ("no_verbatim_skip", {"use_verbatim_skip": False, "fixed_loops": 2}),
    ],
)
def test_strict_causality_eval_mode(name: str, overrides: Dict[str, Any]) -> None:
    """Perturbing token t+1 MUST change logits at positions <= t by exact 0.0.

    Uses FP64 so changing concept count M_max does not trigger 1-ULP FP32 BLAS
    tile-blocking noise, making exact `== 0.0` sensitive down to 1e-16.
    """
    torch.manual_seed(123)
    cfg = _tiny_cfg(**overrides)
    model = CausalSLM(cfg).double().eval()

    x1 = torch.randint(0, cfg.vocab_size, (2, 24))
    with torch.no_grad():
        inv1 = model.inverse_renderer(
            model.embed_tokens(x1), deterministic_boundaries=True
        )

    # Pick perturbation positions including a mid-span position if DLCM merges any pair
    test_positions = [5, 11, 18]
    if cfg.use_dlcm:
        span_ids = inv1.span_ids[0]
        for pos in range(1, 22):
            if int(span_ids[pos].item()) == int(span_ids[pos + 1].item()):
                test_positions.append(pos)
                break

    for t in test_positions:
        x2 = x1.clone()
        # Perturb token t+1 (and also all subsequent tokens to stress span/M_max changes)
        x2[:, t + 1] = (x2[:, t + 1] + 17) % cfg.vocab_size
        if t + 2 < x2.shape[1]:
            x2[:, t + 2 :] = (x2[:, t + 2 :] + 31) % cfg.vocab_size

        with torch.no_grad():
            logits1 = model(x1, return_logits=True).logits
            logits2 = model(x2, return_logits=True).logits

        assert logits1 is not None and logits2 is not None
        prefix_diff = (logits1[:, : t + 1, :] - logits2[:, : t + 1, :]).abs().max().item()
        assert prefix_diff == 0.0, (
            f"[{name}] Future-token leakage detected at t={t}: "
            f"max abs diff on positions <= {t} is {prefix_diff}"
        )


def test_strict_causality_train_mode_with_ste_gumbel() -> None:
    """Even in train() mode with Gumbel-Sigmoid STE, perturbing t+1 yields 0.0 diff <= t."""
    torch.manual_seed(7)
    cfg = _tiny_cfg(fixed_loops=3, use_dlcm=True, use_halting=True)
    model = CausalSLM(cfg).double().train()

    x1 = torch.randint(0, cfg.vocab_size, (2, 20))
    t = 10
    x2 = x1.clone()
    x2[:, t + 1] = (x2[:, t + 1] + 13) % cfg.vocab_size

    torch.manual_seed(999)
    logits1 = model(x1, return_logits=True).logits
    torch.manual_seed(999)
    logits2 = model(x2, return_logits=True).logits

    assert logits1 is not None and logits2 is not None
    prefix_diff = (logits1[:, : t + 1, :] - logits2[:, : t + 1, :]).abs().max().item()
    assert prefix_diff == 0.0, f"Train-mode leakage at t={t}: diff={prefix_diff}"


@pytest.mark.parametrize("one_step_grad", [True, False])
@pytest.mark.parametrize("force_loops", [1, 3])
@pytest.mark.parametrize("ntp_only", [False, True])
def test_gradient_flow_all_critical_components(
    one_step_grad: bool, force_loops: int, ntp_only: bool
) -> None:
    """One backward pass must deliver non-zero finite gradients to every critical block."""
    torch.manual_seed(42)
    cfg = _tiny_cfg(
        one_step_grad=one_step_grad,
        max_grad_loops=3,
        target_loops=2.5,
        lambda_stp=0.0 if ntp_only else 0.02,
        lambda_comp=0.0 if ntp_only else 0.05,
        lambda_halt=0.0 if ntp_only else 0.05,
        lambda_ortho=0.0 if ntp_only else 0.001,
    )
    model = CausalSLM(cfg).train()
    x = torch.randint(0, cfg.vocab_size, (2, 32))
    y = torch.randint(0, cfg.vocab_size, (2, 32))

    out = model(x, targets=y, force_loops=force_loops)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()

    must_have_grad = {
        "embed_tokens": model.embed_tokens.weight,
        "prelude_q_proj": model.inverse_renderer.prelude_layers[0].self_attn.q_proj.weight,
        "dlcm_boundary_w_q": model.inverse_renderer.boundary_detector.w_q.weight,
        "dlcm_boundary_w_k": model.inverse_renderer.boundary_detector.w_k.weight,
        "z_causal_proj": model.inverse_renderer.causal_proj.weight,
        "z_style_proj": model.inverse_renderer.style_proj.weight,
        "latent_slots": model.looped_engine.latent_slots,
        "recurrent_gate_l_weight": model.looped_engine.gate_l.proj.weight,
        "recurrent_gate_l_bias": model.looped_engine.gate_l.proj.bias,
        "recurrent_gate_h_weight": model.looped_engine.gate_h.proj.weight,
        "recurrent_gate_h_bias": model.looped_engine.gate_h.proj.bias,
        "l_module_q_proj": model.looped_engine.l_layers[0].self_attn.q_proj.weight,
        "h_module_q_proj": model.looped_engine.h_layers[0].self_attn.q_proj.weight,
        "halting_head_weight": model.looped_engine.halt_head.head.weight,
        "halting_head_bias": model.looped_engine.halt_head.head.bias,
        "surface_merge_proj": model.surface_renderer.merge_proj.weight,
        "verbatim_skip_gate": model.surface_renderer.verbatim_skip_gate.weight,
        "bos_causal": model.surface_renderer.bos_causal,
        "bos_style": model.surface_renderer.bos_style,
        "coda_q_proj": model.surface_renderer.coda_layers[0].self_attn.q_proj.weight,
    }

    for label, param in must_have_grad.items():
        assert param is not None, f"Missing parameter: {label}"
        assert param.grad is not None, (
            f"No gradient reached {label} (force_loops={force_loops}, ntp_only={ntp_only})"
        )
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {label}"
        grad_norm = float(param.grad.abs().sum().item())
        assert grad_norm > 0.0, (
            f"Zero gradient in {label} (force_loops={force_loops}, ntp_only={ntp_only})"
        )


@pytest.mark.parametrize(
    "ablation_name,overrides",
    [
        ("full_default", {}),
        ("no_dlcm", {"use_dlcm": False}),
        ("no_stp", {"use_stp": False}),
        ("no_verbatim_skip", {"use_verbatim_skip": False}),
        ("no_latent_slots", {"use_latent_slots": False}),
        ("no_halting", {"use_halting": False}),
        ("fixed_loops_2", {"fixed_loops": 2}),
        ("use_moe", {"use_moe": True}),
        ("n_micro_steps_2", {"n_micro_steps": 2}),
        ("full_bptt_no_onestep", {"one_step_grad": False, "fixed_loops": 2}),
        ("no_ortho_loss", {"lambda_ortho": 0.0}),
    ],
)
def test_ablation_toggles_forward_and_backward(
    ablation_name: str, overrides: Dict[str, Any]
) -> None:
    """Every ablation config flag toggled on/off must cleanly run forward + backward."""
    torch.manual_seed(101)
    cfg = _tiny_cfg(**overrides)
    model = CausalSLM(cfg).train()
    x = torch.randint(0, cfg.vocab_size, (2, 24))
    y = torch.randint(0, cfg.vocab_size, (2, 24))

    out = model(x, targets=y)
    assert out.loss is not None and torch.isfinite(out.loss), (
        f"Non-finite loss for ablation {ablation_name}"
    )
    out.loss.backward()

    assert model.embed_tokens.weight.grad is not None
    assert torch.isfinite(model.embed_tokens.weight.grad).all()
    assert model.embed_tokens.weight.grad.abs().sum().item() > 0.0

    if cfg.use_moe:
        assert "moe_loss" in out.aux_losses
        router = model.looped_engine.l_layers[0].mlp.router
        assert router.weight.grad is not None and router.weight.grad.abs().sum().item() > 0.0

    # Also verify eval() inference path works cleanly for every ablation
    model.eval()
    with torch.no_grad():
        eval_out = model(x, targets=y, return_logits=True)
    assert eval_out.logits is not None
    assert eval_out.logits.shape == (2, 24, cfg.vocab_size)
    assert torch.isfinite(eval_out.logits).all()


def test_target_loop_budget_loss_prevents_collapse() -> None:
    """Target-loop budget loss must push up when k < target and down when k > target."""
    # Below target (collapsing toward k=1.0) -> negative grad pushes ponder UP
    p_low = torch.full((2, 8), 1.2, requires_grad=True)
    loss_low = act_ponder_loss(p_low, target_loops=2.5)
    loss_low.backward()
    assert p_low.grad is not None and (p_low.grad < 0.0).all()

    # Above target (wasting k=3.8) -> positive grad pushes ponder DOWN
    p_high = torch.full((2, 8), 3.8, requires_grad=True)
    loss_high = act_ponder_loss(p_high, target_loops=2.5)
    loss_high.backward()
    assert p_high.grad is not None and (p_high.grad > 0.0).all()

    # At exact target -> zero loss
    p_eq = torch.full((2, 8), 2.5, requires_grad=True)
    assert torch.isclose(act_ponder_loss(p_eq, target_loops=2.5), torch.tensor(0.0), atol=1e-6)


def test_causal_slm_135m_parameter_parity() -> None:
    """Full Causal-SLM config must match Baseline SmolLM2-135M parameter count (~135M)."""
    cfg_dict = yaml.safe_load(
        Path("configs/causal_slm_135m.yaml").read_text(encoding="utf-8")
    )
    causal_model = CausalSLM(CausalSLMConfig.from_dict(cfg_dict["model"]))
    base_model = BaselineTransformer(BaselineConfig())

    causal_params = causal_model.count_parameters()
    base_params = base_model.count_parameters()
    rel_diff = abs(causal_params - base_params) / float(base_params)

    assert causal_model.embed_tokens.weight.data_ptr() == causal_model.lm_head.weight.data_ptr()
    # Within 1.5% of Baseline's 134,515,008 parameters
    assert rel_diff < 0.015, (
        f"Parameter parity drift too large: Causal-SLM={causal_params:,} vs "
        f"Baseline={base_params:,} ({rel_diff*100:.2f}%)"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_causal_slm_135m_cuda_single_step_under_10gb() -> None:
    """Full 135M Causal-SLM worst-case 4-loop forward+backward must stay < 10 GB VRAM."""
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    cfg_dict = yaml.safe_load(
        Path("configs/causal_slm_135m.yaml").read_text(encoding="utf-8")
    )
    cfg = CausalSLMConfig.from_dict(cfg_dict["model"])
    model = CausalSLM(cfg).to(device).train()

    x = torch.randint(0, cfg.vocab_size, (4, 2048), device=device)
    y = torch.randint(0, cfg.vocab_size, (4, 2048), device=device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(x, targets=y, force_loops=4)
        assert out.loss is not None

    out.loss.backward()
    torch.cuda.synchronize(device)

    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    assert torch.isfinite(out.loss)
    assert model.inverse_renderer.boundary_detector.w_q.weight.grad is not None
    assert model.looped_engine.l_layers[0].self_attn.q_proj.weight.grad is not None
    assert model.looped_engine.h_layers[0].self_attn.q_proj.weight.grad is not None
    assert model.looped_engine.gate_h.proj.weight.grad is not None
    assert model.looped_engine.halt_head.head.weight.grad is not None
    assert peak_vram_gb < 10.0, (
        f"Causal-SLM 135M peak VRAM ({peak_vram_gb:.2f} GB) exceeded 10 GB cap!"
    )
