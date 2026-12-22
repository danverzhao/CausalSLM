"""Memory-efficient fused linear cross-entropy with Liger Kernel + PyTorch chunked fallback.

Materializing full (B, T, V) logits for V = 49,152 at B=8, T=2048 takes >3 GB in FP32
(and >6 GB including backward gradients). When `liger-kernel` is unavailable (e.g., on
native Windows where Triton is not supported), `ChunkedLinearCrossEntropyFunction`
computes the exact same FP32 cross-entropy loss and gradients chunk-by-chunk along the
token dimension, keeping peak logits memory under ~200 MB.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

try:
    from liger_kernel.transformers.functional import (  # type: ignore[import-not-found]
        liger_fused_linear_cross_entropy,
    )

    HAS_LIGER_KERNEL = True
except Exception:
    liger_fused_linear_cross_entropy = None
    HAS_LIGER_KERNEL = False


class _ChunkedLinearCrossEntropyFunction(torch.autograd.Function):
    """Exact chunked linear + cross-entropy autograd function.

    Computes `F.cross_entropy(F.linear(hidden, weight, bias).float(), targets,
    ignore_index=ignore_index, reduction="mean")` without ever allocating the full
    `(N, V)` logits tensor.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        bias: Optional[torch.Tensor],
        ignore_index: int,
        chunk_size: int,
    ) -> torch.Tensor:
        orig_shape = hidden.shape
        d_model = orig_shape[-1]
        h_flat = hidden.reshape(-1, d_model)
        t_flat = targets.reshape(-1)
        n_tokens = h_flat.shape[0]

        if t_flat.shape[0] != n_tokens:
            raise ValueError(
                f"Mismatched token count: hidden has {n_tokens} tokens, "
                f"targets has {t_flat.shape[0]} tokens."
            )

        valid_mask = t_flat != ignore_index
        valid_count = valid_mask.sum()

        # Match mixed-precision autocast semantics: if hidden is bf16/fp16 and weight
        # is fp32, cast weight/bias to hidden's dtype for fast TensorCore GEMM, then
        # upcast logits chunk to fp32 for numerically exact cross-entropy.
        compute_dtype = (
            h_flat.dtype
            if h_flat.dtype in (torch.bfloat16, torch.float16)
            else weight.dtype
        )
        w_compute = weight.to(compute_dtype)
        b_compute = bias.to(compute_dtype) if bias is not None else None

        loss_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)

        if valid_count.item() > 0:
            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                h_chunk = h_flat[start:end].to(compute_dtype)
                t_chunk = t_flat[start:end]
                logits_chunk = F.linear(h_chunk, w_compute, b_compute).float()
                chunk_loss = F.cross_entropy(
                    logits_chunk,
                    t_chunk,
                    ignore_index=ignore_index,
                    reduction="sum",
                )
                loss_sum = loss_sum + chunk_loss

            mean_loss = loss_sum / valid_count.to(torch.float32)
        else:
            mean_loss = loss_sum

        ctx.save_for_backward(h_flat, weight, t_flat, bias, valid_count)
        ctx.orig_shape = orig_shape
        ctx.ignore_index = ignore_index
        ctx.chunk_size = chunk_size
        ctx.compute_dtype = compute_dtype
        return mean_loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        h_flat, weight, t_flat, bias, valid_count = ctx.saved_tensors
        ignore_index: int = ctx.ignore_index
        chunk_size: int = ctx.chunk_size
        compute_dtype: torch.dtype = ctx.compute_dtype
        n_tokens = h_flat.shape[0]

        grad_h_flat = torch.zeros_like(h_flat) if ctx.needs_input_grad[0] else None
        grad_w_acc = (
            torch.zeros(weight.shape, device=weight.device, dtype=torch.float32)
            if ctx.needs_input_grad[1]
            else None
        )
        grad_b_acc = (
            torch.zeros(bias.shape, device=bias.device, dtype=torch.float32)
            if (bias is not None and ctx.needs_input_grad[3])
            else None
        )

        n_valid = valid_count.item()
        if n_valid > 0:
            scale = grad_output.to(torch.float32) / float(n_valid)
            w_compute = weight.to(compute_dtype)
            b_compute = bias.to(compute_dtype) if bias is not None else None
            h_dtype = h_flat.dtype

            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                h_chunk = h_flat[start:end].to(compute_dtype)
                t_chunk = t_flat[start:end]
                valid_chunk = t_chunk != ignore_index
                if not valid_chunk.any():
                    continue

                # Recompute logits chunk in FP32 for exact softmax gradient
                logits_chunk = F.linear(h_chunk, w_compute, b_compute).float()
                probs = F.softmax(logits_chunk, dim=-1)
                del logits_chunk

                # Subtract 1 at target indices for valid positions
                safe_t = t_chunk.masked_fill(~valid_chunk, 0)
                probs.scatter_add_(
                    dim=-1,
                    index=safe_t.unsqueeze(-1),
                    src=(-valid_chunk.to(probs.dtype)).unsqueeze(-1),
                )
                probs.mul_(valid_chunk.to(probs.dtype).unsqueeze(-1))
                probs.mul_(scale)

                if grad_b_acc is not None:
                    grad_b_acc.add_(probs.sum(dim=0))

                # Cast grad_logits to compute_dtype for fast TensorCore GEMM
                grad_logits_cast = probs.to(compute_dtype)
                del probs

                if grad_h_flat is not None:
                    grad_h_chunk = torch.matmul(grad_logits_cast, w_compute)
                    grad_h_flat[start:end] = grad_h_chunk.to(h_dtype)
                    del grad_h_chunk

                if grad_w_acc is not None:
                    grad_w_chunk = torch.matmul(
                        grad_logits_cast.transpose(0, 1),
                        h_chunk,
                    )
                    grad_w_acc.add_(grad_w_chunk.float())
                    del grad_w_chunk
                del grad_logits_cast

        grad_hidden = (
            grad_h_flat.reshape(ctx.orig_shape) if grad_h_flat is not None else None
        )
        grad_weight = grad_w_acc.to(weight.dtype) if grad_w_acc is not None else None
        grad_bias = (
            grad_b_acc.to(bias.dtype)
            if (grad_b_acc is not None and bias is not None)
            else None
        )
        return grad_hidden, grad_weight, None, grad_bias, None, None


def chunked_linear_cross_entropy(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    lm_head_bias: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Compute exact linear projection + cross-entropy loss in token chunks.

    Args:
        hidden_states: Tensor of shape `(..., d_model)`.
        lm_head_weight: Tensor of shape `(vocab_size, d_model)`.
        targets: Long tensor of shape `(...)` matching `hidden_states.shape[:-1]`.
        lm_head_bias: Optional bias tensor of shape `(vocab_size,)`.
        ignore_index: Target index to ignore in loss calculation.
        chunk_size: Number of flattened tokens processed per chunk.

    Returns:
        Scalar FP32 mean cross-entropy loss tensor.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    return _ChunkedLinearCrossEntropyFunction.apply(
        hidden_states,
        lm_head_weight,
        targets,
        lm_head_bias,
        ignore_index,
        chunk_size,
    )


def fused_linear_cross_entropy(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    lm_head_bias: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    chunk_size: int = 512,
    prefer_liger: bool = True,
) -> torch.Tensor:
    """Use Liger Kernel fused linear CE when available on CUDA; else PyTorch chunked CE."""
    if (
        prefer_liger
        and HAS_LIGER_KERNEL
        and liger_fused_linear_cross_entropy is not None
        and hidden_states.is_cuda
    ):
        d_model = hidden_states.shape[-1]
        return liger_fused_linear_cross_entropy(
            hidden_states.reshape(-1, d_model),
            lm_head_weight,
            targets.reshape(-1),
            bias=lm_head_bias,
            ignore_index=ignore_index,
        )
    return chunked_linear_cross_entropy(
        hidden_states=hidden_states,
        lm_head_weight=lm_head_weight,
        targets=targets,
        lm_head_bias=lm_head_bias,
        ignore_index=ignore_index,
        chunk_size=chunk_size,
    )
