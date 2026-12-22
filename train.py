"""Unified BF16 training loop for Baseline (Model A) and Causal-SLM (Model B).

Features:
  - Deterministic memmap DataLoader from Step 1 (identical stream for both models)
  - BF16 mixed-precision autocast + Liger Kernel / PyTorch chunked CE fallback
  - Cosine LR schedule with linear warmup, AdamW (decoupled weight decay on 2D+ params)
  - Gradient accumulation, gradient clipping, exact token counting, JSONL logging
  - Periodic validation perplexity + passive/active STP & aux-metric logging
  - Graceful `torch.compile` guard on native Windows (no Triton)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml

from data.dataset import create_dataloader
from losses.chunked_ce import HAS_LIGER_KERNEL
from models.baseline import BaselineConfig, BaselineTransformer
from models.causal_slm import CausalSLM, CausalSLMConfig
from models.delta_mor import DeltaMoRConfig, DeltaMoRModel
from models.mor_looped import MoRLoopedConfig, MoRLoopedModel


def load_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(cfg: Dict[str, Any]) -> nn.Module:
    model_type = str(cfg.get("model_type", "baseline")).lower()
    model_cfg = cfg.get("model", {})
    if model_type == "baseline":
        return BaselineTransformer(BaselineConfig.from_dict(model_cfg))
    if model_type == "causal_slm":
        return CausalSLM(CausalSLMConfig.from_dict(model_cfg))
    if model_type == "mor_looped":
        return MoRLoopedModel(MoRLoopedConfig.from_dict(model_cfg))
    if model_type == "delta_mor":
        return DeltaMoRModel(DeltaMoRConfig.from_dict(model_cfg))
    raise ValueError(f"Unknown model_type: {model_type!r}")


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    beta1: float,
    beta2: float,
    eps: float,
) -> torch.optim.AdamW:
    decay_params = []
    no_decay_params = []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        # Apply weight decay only to 2D+ weight matrices (not norms, biases, 1D gates)
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    param_groups = [
        {"params": decay_params, "weight_decay": float(weight_decay)},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    use_fused = torch.cuda.is_available() and sys.platform != "darwin"
    try:
        return torch.optim.AdamW(
            param_groups,
            lr=float(lr),
            betas=(float(beta1), float(beta2)),
            eps=float(eps),
            fused=use_fused,
        )
    except Exception:
        return torch.optim.AdamW(
            param_groups,
            lr=float(lr),
            betas=(float(beta1), float(beta2)),
            eps=float(eps),
        )


def get_cosine_lr(
    step: int,
    max_steps: int,
    warmup_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    if step >= max_steps:
        return min_lr
    denom = max(1, max_steps - warmup_steps)
    progress = float(step - warmup_steps) / float(denom)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine


def _infinite_batches(
    data_dir: Path,
    split: str,
    seq_len: int,
    batch_size: int,
    seed: int,
    num_workers: int,
    start_epoch: int = 0,
    start_sequence: int = 0,
) -> Iterator[Tuple[int, torch.Tensor, torch.Tensor]]:
    epoch = start_epoch
    seq_offset = start_sequence
    while True:
        loader, ds = create_dataloader(
            data_dir=data_dir,
            split=split,
            seq_len=seq_len,
            batch_size=batch_size,
            seed=seed,
            shuffle=True,
            epoch=epoch,
            start_sequence=seq_offset,
            num_workers=num_workers,
            drop_last=True,
        )
        try:
            for x, y in loader:
                yield epoch, x, y
        finally:
            ds.close()
        epoch += 1
        seq_offset = 0


@torch.no_grad()
def evaluate(
    model: nn.Module,
    data_dir: Path,
    split: str,
    seq_len: int,
    batch_size: int,
    max_batches: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    num_workers: int = 0,
) -> Dict[str, float]:
    model.eval()
    loader, ds = create_dataloader(
        data_dir=data_dir,
        split=split,
        seq_len=seq_len,
        batch_size=batch_size,
        seed=0,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    totals: Dict[str, float] = {"loss": 0.0, "ntp_loss": 0.0}
    extra_sums: Dict[str, float] = {}
    n_batches = 0
    use_amp = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)

    try:
        for i, (x, y) in enumerate(loader):
            if i >= max_batches:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=use_amp,
            ):
                out = model(x, targets=y)

            totals["loss"] += float(out.loss.item()) if out.loss is not None else 0.0
            totals["ntp_loss"] += (
                float(out.ntp_loss.item()) if out.ntp_loss is not None else 0.0
            )
            for k, v in out.metrics.items():
                if k != "ntp_loss":
                    extra_sums[k] = extra_sums.get(k, 0.0) + float(v)
            n_batches += 1
    finally:
        ds.close()

    model.train()
    denom = max(1, n_batches)
    res = {
        "val_loss": totals["loss"] / denom,
        "val_ntp_loss": totals["ntp_loss"] / denom,
    }
    res["val_ppl"] = float(math.exp(min(20.0, res["val_ntp_loss"])))
    for k, v in extra_sums.items():
        res[f"val_{k}"] = v / denom
    return res


def maybe_compile(model: nn.Module, use_compile: bool) -> nn.Module:
    if not use_compile:
        return model
    try:
        import triton  # type: ignore[import-not-found]  # noqa: F401
    except Exception:
        print(
            "[train] Skipping torch.compile: Triton is unavailable on this OS "
            "(eager BF16 + Flash/MemEfficient SDPA active)."
        )
        return model
    print("[train] Compiling model with torch.compile()...")
    return torch.compile(model)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Baseline or Causal-SLM.")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML training configuration.",
    )
    parser.add_argument("--data_dir", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--grad_accum_steps", type=int, default=None)
    parser.add_argument("--seq_len", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--warmup_steps", type=int, default=None)
    parser.add_argument("--log_interval", type=int, default=None)
    parser.add_argument("--eval_interval", type=int, default=None)
    parser.add_argument("--eval_batches", type=int, default=None)
    parser.add_argument("--save_interval", type=int, default=None)
    parser.add_argument(
        "--keep_last_k_ckpts",
        type=int,
        default=None,
        help="Keep only the latest K ckpt_step_*.pt files in output_dir (0 = keep all).",
    )
    parser.add_argument("--gradient_checkpointing", action="store_true", default=None)
    parser.add_argument(
        "--no_gradient_checkpointing",
        dest="gradient_checkpointing",
        action="store_false",
    )
    parser.add_argument("--use_compile", action="store_true", default=None)
    parser.add_argument("--no_compile", dest="use_compile", action="store_false")
    parser.add_argument("--use_moe", action="store_true", default=None)
    parser.add_argument("--use_jepa_aux", action="store_true", default=None)
    parser.add_argument("--no_jepa_aux", dest="use_jepa_aux", action="store_false")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional checkpoint `.pt` path to resume model, optimizer, and exact data stream.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)

    # Apply CLI overrides cleanly
    data_cfg = cfg.setdefault("data", {})
    train_cfg = cfg.setdefault("train", {})
    model_cfg = cfg.setdefault("model", {})

    if args.data_dir is not None:
        data_cfg["data_dir"] = str(args.data_dir)
    if args.seq_len is not None:
        data_cfg["seq_len"] = int(args.seq_len)
        model_cfg["max_seq_len"] = max(
            int(model_cfg.get("max_seq_len", 2048)), int(args.seq_len)
        )
    if args.seed is not None:
        data_cfg["seed"] = int(args.seed)
    if args.output_dir is not None:
        train_cfg["output_dir"] = str(args.output_dir)
    if args.max_steps is not None:
        train_cfg["max_steps"] = int(args.max_steps)
    if args.batch_size is not None:
        train_cfg["batch_size"] = int(args.batch_size)
    if args.grad_accum_steps is not None:
        train_cfg["grad_accum_steps"] = int(args.grad_accum_steps)
    if args.lr is not None:
        train_cfg["lr"] = float(args.lr)
    if args.warmup_steps is not None:
        train_cfg["warmup_steps"] = int(args.warmup_steps)
    if args.log_interval is not None:
        train_cfg["log_interval"] = int(args.log_interval)
    if args.eval_interval is not None:
        train_cfg["eval_interval"] = int(args.eval_interval)
    if args.eval_batches is not None:
        train_cfg["eval_batches"] = int(args.eval_batches)
    if args.save_interval is not None:
        train_cfg["save_interval"] = int(args.save_interval)
    if args.keep_last_k_ckpts is not None:
        train_cfg["keep_last_k_ckpts"] = int(args.keep_last_k_ckpts)
    if args.gradient_checkpointing is not None:
        model_cfg["gradient_checkpointing"] = bool(args.gradient_checkpointing)
    if args.use_compile is not None:
        train_cfg["use_compile"] = bool(args.use_compile)
    if args.use_moe is not None:
        model_cfg["use_moe"] = bool(args.use_moe)
    if args.use_jepa_aux is not None:
        model_cfg["use_jepa_aux"] = bool(args.use_jepa_aux)

    seed = int(data_cfg.get("seed", 42))
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype_name = str(train_cfg.get("dtype", "bfloat16")).lower()
    if dtype_name == "bfloat16" and device.type == "cuda" and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    elif dtype_name == "float16" and device.type == "cuda":
        amp_dtype = torch.float16
    else:
        amp_dtype = torch.float32
    use_amp = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(device)

    model = build_model(cfg).to(device)
    param_count = (
        model.count_parameters()
        if hasattr(model, "count_parameters")
        else sum(p.numel() for p in model.parameters())
    )
    raw_model = model
    model = maybe_compile(model, bool(train_cfg.get("use_compile", False)))

    optimizer = build_optimizer(
        raw_model,
        lr=float(train_cfg.get("lr", 6e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.1)),
        beta1=float(train_cfg.get("beta1", 0.9)),
        beta2=float(train_cfg.get("beta2", 0.95)),
        eps=float(train_cfg.get("eps", 1e-8)),
    )

    output_dir = Path(train_cfg.get("output_dir", "runs/default"))
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"

    data_dir = Path(data_cfg["data_dir"])
    seq_len = int(data_cfg.get("seq_len", 2048))
    num_workers = int(data_cfg.get("num_workers", 0))
    batch_size = int(train_cfg.get("batch_size", 4))
    grad_accum = int(train_cfg.get("grad_accum_steps", 1))
    max_steps = int(train_cfg.get("max_steps", 100))
    warmup_steps = int(train_cfg.get("warmup_steps", 10))
    max_lr = float(train_cfg.get("lr", 6e-4))
    min_lr = float(train_cfg.get("min_lr", 6e-5))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    log_interval = int(train_cfg.get("log_interval", 10))
    eval_interval = int(train_cfg.get("eval_interval", 50))
    eval_batches = int(train_cfg.get("eval_batches", 16))
    save_interval = int(train_cfg.get("save_interval", 0))
    keep_last_k_ckpts = int(train_cfg.get("keep_last_k_ckpts", 0))

    tokens_per_step = batch_size * seq_len * grad_accum
    start_step = 0
    tokens_seen = 0
    start_epoch = 0
    start_sequence = 0

    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)
        start_step = int(ckpt["step"])
        tokens_seen = int(ckpt["tokens_seen"])

        # Compute exact epoch & sequence offset for deterministic resume
        _, probe_ds = create_dataloader(
            data_dir=data_dir,
            split="train",
            seq_len=seq_len,
            batch_size=batch_size,
            seed=seed,
            shuffle=True,
            num_workers=0,
            drop_last=True,
        )
        usable_seqs_per_epoch = max(1, (len(probe_ds) // batch_size) * batch_size)
        probe_ds.close()
        total_seqs_consumed = tokens_seen // seq_len
        start_epoch = total_seqs_consumed // usable_seqs_per_epoch
        start_sequence = total_seqs_consumed % usable_seqs_per_epoch
        print(
            f"[train] Resuming from {args.resume}: step={start_step}, "
            f"tokens_seen={tokens_seen:,}, epoch={start_epoch}, start_seq={start_sequence:,}"
        )

    print(
        f"[train] model={cfg.get('model_type')} params={param_count:,} "
        f"device={device} dtype={amp_dtype} liger={HAS_LIGER_KERNEL} "
        f"grad_ckpt={model_cfg.get('gradient_checkpointing', False)}"
    )
    print(
        f"[train] data={data_dir} seq_len={seq_len} micro_bs={batch_size} "
        f"grad_accum={grad_accum} tokens/step={tokens_per_step:,} max_steps={max_steps}"
    )

    batch_iter = _infinite_batches(
        data_dir=data_dir,
        split="train",
        seq_len=seq_len,
        batch_size=batch_size,
        seed=seed,
        num_workers=num_workers,
        start_epoch=start_epoch,
        start_sequence=start_sequence,
    )

    model.train()
    session_tokens = 0
    total_train_time = 0.0
    step_losses: list[float] = []
    last_val_metrics: Dict[str, float] = {}

    if args.resume is not None and metrics_path.exists():
        # Keep only records with step <= start_step so resumed metrics.jsonl is strictly monotonic
        kept_lines = []
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if int(rec.get("step", 0)) <= start_step:
                    kept_lines.append(line)
            except Exception:
                continue
        metrics_path.write_text(
            ("\n".join(kept_lines) + "\n") if kept_lines else "",
            encoding="utf-8",
        )
        log_mode = "a"
    else:
        log_mode = "w"

    with metrics_path.open(log_mode, encoding="utf-8") as log_f:
        for step in range(start_step + 1, max_steps + 1):
            t_step_start = time.perf_counter()
            lr = get_cosine_lr(step - 1, max_steps, warmup_steps, max_lr, min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            accum_ntp = 0.0
            accum_metrics: Dict[str, float] = {}

            for _ in range(grad_accum):
                epoch, x, y = next(batch_iter)
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=use_amp,
                ):
                    out = model(x, targets=y)
                    assert out.loss is not None
                    scaled_loss = out.loss / float(grad_accum)

                scaled_loss.backward()

                accum_loss += float(out.loss.detach().item()) / float(grad_accum)
                if out.ntp_loss is not None:
                    accum_ntp += float(out.ntp_loss.detach().item()) / float(grad_accum)
                for k, v in out.metrics.items():
                    if k != "ntp_loss":
                        accum_metrics[k] = accum_metrics.get(k, 0.0) + float(v) / float(
                            grad_accum
                        )

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip).item()
            )
            optimizer.step()
            if hasattr(raw_model, "update_ema"):
                raw_model.update_ema()

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = time.perf_counter() - t_step_start
            total_train_time += dt
            tokens_seen += tokens_per_step
            session_tokens += tokens_per_step
            tok_per_sec = tokens_per_step / max(dt, 1e-6)
            peak_vram_gb = (
                torch.cuda.max_memory_allocated(device) / (1024**3)
                if device.type == "cuda"
                else 0.0
            )
            step_losses.append(accum_loss)

            record: Dict[str, Any] = {
                "step": step,
                "epoch": epoch,
                "tokens_seen": tokens_seen,
                "loss": round(accum_loss, 5),
                "ntp_loss": round(accum_ntp, 5),
                "lr": lr,
                "grad_norm": round(grad_norm, 4),
                "tok_per_sec": round(tok_per_sec, 1),
                "step_ms": round(dt * 1000.0, 1),
                "peak_vram_gb": round(peak_vram_gb, 3),
            }
            for k, v in accum_metrics.items():
                record[k] = round(v, 5)

            if eval_interval > 0 and (step % eval_interval == 0 or step == max_steps):
                last_val_metrics = evaluate(
                    model=model,
                    data_dir=data_dir,
                    split="val",
                    seq_len=seq_len,
                    batch_size=batch_size,
                    max_batches=eval_batches,
                    device=device,
                    amp_dtype=amp_dtype,
                    num_workers=num_workers,
                )
                record.update({k: round(v, 5) for k, v in last_val_metrics.items()})

            log_f.write(json.dumps(record) + "\n")
            log_f.flush()

            if step == 1 or step % log_interval == 0 or step == max_steps:
                stp_str = (
                    f" stp={record['stp_loss']:.4f}" if "stp_loss" in record else ""
                )
                extra_str = ""
                if "compression_ratio" in record:
                    extra_str += f" R={record['compression_ratio']:.2f}"
                if "avg_loops" in record:
                    extra_str += f" k={record['avg_loops']:.2f}"
                if "frac_zero_loops" in record:
                    extra_str += f" z0={record['frac_zero_loops']:.2f}"
                if "jepa_loss" in record:
                    extra_str += f" jepa={record['jepa_loss']:.3f}"
                val_str = (
                    f" | val_loss={record['val_loss']:.4f} val_ppl={record['val_ppl']:.2f}"
                    if "val_loss" in record
                    else ""
                )
                print(
                    f"step {step:5d}/{max_steps} | tok={tokens_seen:>10,d} | "
                    f"loss={accum_loss:.4f}{stp_str}{extra_str} | gnorm={grad_norm:.2f} | "
                    f"lr={lr:.2e} | {tok_per_sec:,.0f} tok/s | "
                    f"vram={peak_vram_gb:.2f} GB{val_str}",
                    flush=True,
                )

            if save_interval > 0 and (step % save_interval == 0 or step == max_steps):
                ckpt_path = output_dir / f"ckpt_step_{step:06d}.pt"
                torch.save(
                    {
                        "step": step,
                        "tokens_seen": tokens_seen,
                        "config": cfg,
                        "model_state_dict": raw_model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                    },
                    ckpt_path,
                )
                if keep_last_k_ckpts > 0:
                    all_ckpts = sorted(output_dir.glob("ckpt_step_*.pt"))
                    for old_ckpt in all_ckpts[:-keep_last_k_ckpts]:
                        try:
                            old_ckpt.unlink()
                        except OSError:
                            pass

    avg_tok_per_sec = session_tokens / max(total_train_time, 1e-6)
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else 0.0
    )
    summary = {
        "model_type": cfg.get("model_type"),
        "param_count": param_count,
        "steps": max_steps,
        "tokens_seen": tokens_seen,
        "initial_loss": step_losses[0] if step_losses else None,
        "final_loss": step_losses[-1] if step_losses else None,
        "avg_tok_per_sec": round(avg_tok_per_sec, 1),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "final_val": last_val_metrics,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"[train] Done: {max_steps} steps ({tokens_seen:,} tokens) | "
        f"loss {summary['initial_loss']:.4f} -> {summary['final_loss']:.4f} | "
        f"avg {avg_tok_per_sec:,.0f} tok/s | peak VRAM {peak_vram_gb:.2f} GB"
    )
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.exit(main())
