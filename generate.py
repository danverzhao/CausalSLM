r"""Interactive / CLI text generation from a local training checkpoint.

Usage:
    .\.venv\Scripts\python.exe generate.py --ckpt runs/smoke_baseline_step2/ckpt_step_000050.pt --prompt "Once upon a time"
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from train import build_model


@torch.no_grad()
def generate_tokens(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    top_k: int = 50,
    eos_token_id: Optional[int] = None,
) -> torch.Tensor:
    model.eval()
    device = input_ids.device
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    max_seq_len = getattr(getattr(model, "config", None), "max_seq_len", 2048)

    ids = input_ids
    for _ in range(max_new_tokens):
        ctx = ids[:, -max_seq_len:]
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=use_amp,
        ):
            out = model(ctx, return_logits=True)
            assert out.logits is not None
            next_logits = out.logits[:, -1, :].float()

        if temperature <= 0.0:
            next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
        else:
            next_logits = next_logits / float(temperature)
            if top_k > 0 and top_k < next_logits.shape[-1]:
                top_vals, _ = torch.topk(next_logits, top_k, dim=-1)
                thresh = top_vals[:, -1:].expand_as(next_logits)
                next_logits = next_logits.masked_fill(next_logits < thresh, float("-inf"))
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        ids = torch.cat([ids, next_token], dim=1)
        if eos_token_id is not None and int(next_token.item()) == eos_token_id:
            break

    return ids


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text from a local checkpoint.")
    parser.add_argument(
        "--ckpt",
        type=Path,
        required=True,
        help="Path to checkpoint `.pt` saved by train.py.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="The water boils at 100 degrees Celsius because",
        help="Prompt text to continue.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="HuggingFaceTB/SmolLM2-135M",
        help="Tokenizer ID (cached locally after Step 1).",
    )
    parser.add_argument("--max_new_tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    prompt_ids = tokenizer.encode(args.prompt, add_special_tokens=False)
    if not prompt_ids:
        prompt_ids = [int(tokenizer.eos_token_id)]

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out_ids = generate_tokens(
        model=model,
        input_ids=input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        eos_token_id=int(tokenizer.eos_token_id),
    )

    text = tokenizer.decode(out_ids[0].tolist(), skip_special_tokens=True)
    print(f"=== Checkpoint: {args.ckpt} (step={ckpt.get('step')}, tokens={ckpt.get('tokens_seen'):,}) ===")
    print(f"Prompt: {args.prompt!r}")
    print("--- Generated Output ---")
    print(text)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.exit(main())
