r"""Export a lightweight inference-only checkpoint (~270 MB vs ~1.6 GB training ckpt).

Reads a training checkpoint saved by `train.py` strictly on CPU, strips optimizer
states, casts weights to bf16/fp16/fp32, and writes a clean inference `.pt` file
compatible with `website/backend/hf_space/app.py` and `website/backend/modal/modal_app.py`.

Usage (run after training finishes or on a finished checkpoint):
    python website/scripts/export_inference_weights.py ^
        --ckpt runs/sanity_causal_slm_1b/ckpt_step_001000.pt ^
        --out website/exports/causal_slm_135m.pt ^
        --dtype bfloat16
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import torch

DTYPE_MAP: Dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def export_weights(ckpt_path: Path, out_path: Path, dtype_name: str) -> None:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    target_dtype = DTYPE_MAP[dtype_name]
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    state_dict = ckpt.get("model_state_dict") or ckpt.get("state_dict")
    if state_dict is None:
        raise KeyError("Checkpoint does not contain 'model_state_dict' or 'state_dict'.")

    slim_state = {}
    for k, v in state_dict.items():
        if torch.is_tensor(v) and v.is_floating_point():
            slim_state[k] = v.detach().to(device="cpu", dtype=target_dtype).contiguous()
        elif torch.is_tensor(v):
            slim_state[k] = v.detach().to(device="cpu").contiguous()
        else:
            slim_state[k] = v

    payload = {
        "config": ckpt["config"],
        "model_state_dict": slim_state,
        "step": ckpt.get("step"),
        "tokens_seen": ckpt.get("tokens_seen"),
        "exported_dtype": dtype_name,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)

    src_mb = ckpt_path.stat().st_size / (1024 * 1024)
    dst_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported {ckpt_path} ({src_mb:.1f} MB) -> {out_path} ({dst_mb:.1f} MB, {dtype_name})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Strip optimizer states for cloud deployment.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Source training checkpoint .pt")
    parser.add_argument("--out", type=Path, required=True, help="Output inference-only .pt path")
    parser.add_argument(
        "--dtype",
        choices=list(DTYPE_MAP.keys()),
        default="bfloat16",
        help="Target floating-point dtype for exported weights (default: bfloat16).",
    )
    args = parser.parse_args()
    export_weights(args.ckpt, args.out, args.dtype)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
