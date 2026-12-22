r"""Evaluate held-out validation perplexity across all domain splits (README Section 7.1).

Evaluates a saved Baseline or Causal-SLM checkpoint across `val` and all per-source
validation splits (`val_fineweb_edu`, `val_finemath`, `val_codeparrot_clean`, etc.)
found in `data_dir/manifest.json`. Supports `--force_loops` for Causal-SLM loop-depth
scaling on language modeling perplexity.

Usage:
    .\.venv\Scripts\python.exe eval/eval_ppl.py --ckpt runs/smoke_causal_slm_step4/ckpt_step_000050.pt --data_dir data/shards_dev
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.dataset import create_dataloader, load_manifest
from train import build_model


def load_checkpoint_model(
    ckpt_path: Path, device: torch.device
) -> tuple[torch.nn.Module, Dict[str, Any], Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    meta = {
        "ckpt": str(ckpt_path),
        "model_type": cfg.get("model_type"),
        "step": ckpt.get("step"),
        "tokens_seen": ckpt.get("tokens_seen"),
        "param_count": (
            model.count_parameters()
            if hasattr(model, "count_parameters")
            else sum(p.numel() for p in model.parameters())
        ),
    }
    return model, cfg, meta


@torch.no_grad()
def evaluate_split_ppl(
    model: torch.nn.Module,
    data_dir: Path,
    split: str,
    seq_len: int = 2048,
    batch_size: int = 4,
    max_batches: Optional[int] = None,
    device: Optional[torch.device] = None,
    force_loops: Optional[int] = None,
) -> Dict[str, float]:
    if device is None:
        device = next(model.parameters()).device
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    supports_loops = bool(getattr(model, "supports_force_loops", False))

    loader, ds = create_dataloader(
        data_dir=data_dir,
        split=split,
        seq_len=seq_len,
        batch_size=batch_size,
        seed=0,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    total_nll = 0.0
    total_tokens = 0
    extra_sums: Dict[str, float] = {}
    n_batches = 0

    try:
        for i, (x, y) in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            n_toks = int(y.numel())

            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_amp,
            ):
                if supports_loops and force_loops is not None:
                    out = model(x, targets=y, force_loops=force_loops)
                else:
                    out = model(x, targets=y)

            assert out.ntp_loss is not None
            total_nll += float(out.ntp_loss.item()) * n_toks
            total_tokens += n_toks
            for k, v in out.metrics.items():
                if k != "ntp_loss":
                    extra_sums[k] = extra_sums.get(k, 0.0) + float(v) * n_toks
            n_batches += 1
    finally:
        ds.close()

    denom = max(1, total_tokens)
    mean_ntp = total_nll / denom
    res: Dict[str, float] = {
        "tokens_evaluated": float(total_tokens),
        "batches": float(n_batches),
        "ntp_loss": round(mean_ntp, 5),
        "ppl": round(float(math.exp(min(20.0, mean_ntp))), 3),
    }
    for k, v in extra_sums.items():
        res[k] = round(v / denom, 5)
    return res


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate held-out per-domain validation perplexity."
    )
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, default=Path("data/shards_dev"))
    parser.add_argument(
        "--splits",
        type=str,
        default=None,
        help="Comma-separated val splits (default: all val* splits in manifest.json).",
    )
    parser.add_argument("--seq_len", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument(
        "--force_loops",
        type=int,
        default=None,
        help="Optional forced loop depth k (Causal-SLM only).",
    )
    parser.add_argument("--out_json", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, meta = load_checkpoint_model(args.ckpt, device)

    manifest = load_manifest(args.data_dir)
    if args.splits is not None:
        splits: List[str] = [s.strip() for s in args.splits.split(",") if s.strip()]
    else:
        splits = [s for s in manifest["splits"].keys() if s.startswith("val")]

    results: Dict[str, Dict[str, float]] = {}
    print(
        f"=== Per-Domain PPL Eval: {meta['model_type']} "
        f"(step={meta['step']}, tokens={meta['tokens_seen']}, force_loops={args.force_loops}) ==="
    )
    for split in splits:
        metrics = evaluate_split_ppl(
            model=model,
            data_dir=args.data_dir,
            split=split,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            max_batches=args.max_batches,
            device=device,
            force_loops=args.force_loops,
        )
        results[split] = metrics
        extra = ""
        if "compression_ratio" in metrics:
            extra += f" | R={metrics['compression_ratio']:.2f}"
        if "avg_loops" in metrics:
            extra += f" | k={metrics['avg_loops']:.2f}"
        if "frac_zero_loops" in metrics:
            extra += f" | z0={metrics['frac_zero_loops']:.2f}"
        print(
            f"  {split:22s}: ntp={metrics['ntp_loss']:.4f} | "
            f"ppl={metrics['ppl']:8.2f} | stp={metrics.get('stp_loss', 0.0):.4f}{extra}"
        )

    report = {
        "meta": meta,
        "force_loops": args.force_loops,
        "splits": results,
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved PPL report to {args.out_json}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.exit(main())
