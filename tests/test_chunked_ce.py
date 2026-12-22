"""Unit tests for Liger Kernel / PyTorch chunked linear cross-entropy fallback."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from losses.chunked_ce import (
    HAS_LIGER_KERNEL,
    chunked_linear_cross_entropy,
    fused_linear_cross_entropy,
)


def _reference_linear_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None = None,
    ignore_index: int = -100,
) -> torch.Tensor:
    compute_dtype = (
        hidden.dtype
        if hidden.dtype in (torch.bfloat16, torch.float16)
        else weight.dtype
    )
    logits = F.linear(
        hidden.reshape(-1, hidden.shape[-1]).to(compute_dtype),
        weight.to(compute_dtype),
        bias.to(compute_dtype) if bias is not None else None,
    ).float()
    return F.cross_entropy(logits, targets.reshape(-1), ignore_index=ignore_index)


@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("chunk_size", [7, 16, 64])
def test_chunked_ce_matches_reference_fp32(use_bias: bool, chunk_size: int) -> None:
    torch.manual_seed(0)
    b, t, d, v = 3, 19, 32, 128
    h_ref = torch.randn(b, t, d, requires_grad=True)
    w_ref = torch.randn(v, d, requires_grad=True)
    b_ref = torch.randn(v, requires_grad=True) if use_bias else None
    targets = torch.randint(0, v, (b, t))
    targets[0, 3] = -100
    targets[2, -1] = -100

    h_chk = h_ref.detach().clone().requires_grad_(True)
    w_chk = w_ref.detach().clone().requires_grad_(True)
    b_chk = b_ref.detach().clone().requires_grad_(True) if use_bias else None

    loss_ref = _reference_linear_ce(h_ref, w_ref, targets, b_ref)
    loss_ref.backward()

    loss_chk = chunked_linear_cross_entropy(
        h_chk, w_chk, targets, b_chk, ignore_index=-100, chunk_size=chunk_size
    )
    loss_chk.backward()

    assert torch.allclose(loss_chk, loss_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h_chk.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_chk.grad, w_ref.grad, atol=1e-5, rtol=1e-5)
    if use_bias:
        assert b_chk is not None and b_ref is not None
        assert torch.allclose(b_chk.grad, b_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_chunked_ce_mixed_bf16_cuda_and_vram() -> None:
    device = torch.device("cuda")
    torch.manual_seed(42)

    # First verify numerical closeness with mixed bf16 hidden + fp32 weight
    b, t, d, v = 2, 64, 64, 512
    h_ref = torch.randn(b, t, d, device=device, dtype=torch.bfloat16, requires_grad=True)
    w_ref = torch.randn(v, d, device=device, dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, v, (b, t), device=device)

    h_chk = h_ref.detach().clone().requires_grad_(True)
    w_chk = w_ref.detach().clone().requires_grad_(True)

    loss_ref = _reference_linear_ce(h_ref, w_ref, targets)
    loss_ref.backward()

    loss_chk = fused_linear_cross_entropy(h_chk, w_chk, targets, chunk_size=32)
    loss_chk.backward()

    assert torch.allclose(loss_chk, loss_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(h_chk.grad, h_ref.grad, atol=2e-2, rtol=2e-2)
    assert torch.allclose(w_chk.grad, w_ref.grad, atol=2e-2, rtol=2e-2)

    # Now verify realistic SmolLM2 vocab_size=49152 memory footprint stays tiny
    # B=4, T=2048, D=576, V=49152 (full fp32 logits would be 1.61 GB forward alone!)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    base_mem = torch.cuda.memory_allocated(device)

    h_big = torch.randn(4, 2048, 576, device=device, dtype=torch.bfloat16, requires_grad=True)
    w_big = torch.randn(49152, 576, device=device, dtype=torch.float32, requires_grad=True)
    t_big = torch.randint(0, 49152, (4, 2048), device=device)

    loss_big = fused_linear_cross_entropy(h_big, w_big, t_big, chunk_size=512)
    loss_big.backward()
    torch.cuda.synchronize(device)

    peak_delta_mb = (torch.cuda.max_memory_allocated(device) - base_mem) / (1024**2)
    # Full logits + grad_logits would exceed 3,200 MB; chunked should be well under 750 MB
    assert torch.isfinite(loss_big)
    assert peak_delta_mb < 750.0, f"Peak VRAM delta too high: {peak_delta_mb:.1f} MB"
    assert isinstance(HAS_LIGER_KERNEL, bool)
