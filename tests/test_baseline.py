"""Unit tests for Step 2: Baseline SmolLM2-135M Dense Transformer & STP loss."""

from __future__ import annotations

import pytest
import torch

from losses.stp_loss import geodesic_stp_loss, loop_trajectory_stp_loss
from models.baseline import BaselineConfig, BaselineTransformer


def test_smollm2_135m_exact_parameter_count() -> None:
    cfg = BaselineConfig()
    model = BaselineTransformer(cfg)
    assert model.embed_tokens.weight.data_ptr() == model.lm_head.weight.data_ptr()
    # Exact HuggingFaceTB/SmolLM2-135M parameter count
    assert model.count_parameters() == 134_515_008


def test_stp_loss_geometric_properties() -> None:
    # 1. Perfectly linear trajectory -> L_STP == 0.0
    t = torch.arange(10, dtype=torch.float32).view(1, 10, 1)
    direction = torch.tensor([[[1.0, -2.0, 0.5, 3.0]]])
    h_linear = t * direction
    loss_lin = geodesic_stp_loss(h_linear, strides=(1,))
    assert torch.isclose(loss_lin, torch.tensor(0.0), atol=1e-5)

    # 2. Alternating reversal (angle = 180 deg) -> L_STP == 2.0
    signs = torch.tensor([1.0, -1.0] * 5).view(1, 10, 1)
    h_zig = signs * direction
    loss_zig = geodesic_stp_loss(h_zig, strides=(1,))
    assert torch.isclose(loss_zig, torch.tensor(2.0), atol=1e-5)

    # 3. Gradient flow when detach=False vs detached when detach=True
    h = torch.randn(2, 12, 16, requires_grad=True)
    loss_detached = geodesic_stp_loss(h, detach=True)
    assert not loss_detached.requires_grad

    loss_active = geodesic_stp_loss(h, detach=False)
    assert loss_active.requires_grad
    loss_active.backward()
    assert h.grad is not None and h.grad.abs().sum().item() > 0.0

    # 4. Loop trajectory helper
    states = [torch.randn(2, 5, 16, requires_grad=True) for _ in range(4)]
    loop_loss = loop_trajectory_stp_loss(states)
    assert loop_loss.requires_grad
    assert 0.0 <= float(loop_loss.item()) <= 2.0 + 1e-5


def test_baseline_strict_causality() -> None:
    torch.manual_seed(0)
    cfg = BaselineConfig(
        vocab_size=256,
        d_model=64,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        intermediate_size=128,
        max_seq_len=64,
    )
    model = BaselineTransformer(cfg).eval()

    x1 = torch.randint(0, 256, (2, 16))
    x2 = x1.clone()
    # Perturb token at position t+1 = 9
    x2[:, 9] = (x2[:, 9] + 1) % 256

    with torch.no_grad():
        logits1 = model(x1, return_logits=True).logits
        logits2 = model(x2, return_logits=True).logits

    assert logits1 is not None and logits2 is not None
    # Positions <= 8 must be strictly unaffected (0.0 max diff)
    max_diff_prefix = (logits1[:, :9, :] - logits2[:, :9, :]).abs().max().item()
    assert max_diff_prefix == 0.0
    # Position >= 9 should differ
    max_diff_suffix = (logits1[:, 9:, :] - logits2[:, 9:, :]).abs().max().item()
    assert max_diff_suffix > 0.0


def test_baseline_passive_stp_is_detached() -> None:
    torch.manual_seed(1)
    cfg = BaselineConfig(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        intermediate_size=128,
        max_seq_len=32,
        log_stp=True,
        lambda_stp=0.0,
    )
    model = BaselineTransformer(cfg)
    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))

    out = model(x, targets=y)
    assert out.stp_loss is not None
    assert not out.stp_loss.requires_grad
    assert 0.0 <= float(out.stp_loss.item()) <= 2.0 + 1e-5
    assert out.loss is not None and out.ntp_loss is not None
    assert torch.equal(out.loss, out.ntp_loss)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_baseline_135m_cuda_forward_backward_under_10gb() -> None:
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    cfg = BaselineConfig(gradient_checkpointing=True, ce_chunk_size=512)
    model = BaselineTransformer(cfg).to(device)
    x = torch.randint(0, cfg.vocab_size, (4, 2048), device=device)
    y = torch.randint(0, cfg.vocab_size, (4, 2048), device=device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(x, targets=y)
        assert out.loss is not None

    out.loss.backward()
    torch.cuda.synchronize(device)

    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    assert torch.isfinite(out.loss)
    assert model.embed_tokens.weight.grad is not None
    assert model.embed_tokens.weight.grad.abs().sum().item() > 0.0
    assert model.layers[0].self_attn.q_proj.weight.grad is not None
    assert model.layers[-1].mlp.down_proj.weight.grad is not None
    assert peak_vram_gb < 10.0, f"Peak VRAM {peak_vram_gb:.2f} GB exceeded 10 GB budget"
