r"""Zero-Shot Benchmark Wrapper for `lm-evaluation-harness` (README Section 7.2).

Supports both Model A (Baseline) and Model B (Causal-SLM, with optional `--force_loops`)
on standard zero-shot reasoning and verbatim recall tasks:
  - Reasoning:        arc_easy, openbookqa, piqa, hellaswag
  - Verbatim/Recall:  boolq, lambada_openai

The core scorer (`LocalCheckpointEvaluator`) is pure PyTorch and works with or without
`lm-eval` installed. To run full `lm-evaluation-harness` benchmarks:
    .\.venv\Scripts\pip.exe install lm-eval>=0.4.5
    .\.venv\Scripts\python.exe eval/run_lm_eval.py --ckpt runs/.../ckpt.pt --tasks arc_easy,openbookqa,piqa,hellaswag,boolq,lambada_openai
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.eval_ppl import load_checkpoint_model

DEFAULT_TASKS = (
    "arc_easy",
    "openbookqa",
    "piqa",
    "hellaswag",
    "boolq",
    "lambada_openai",
)


class LocalCheckpointEvaluator:
    """Pure-PyTorch log-likelihood & generation scorer for Baseline and Causal-SLM."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        device: torch.device,
        max_seq_len: int = 2048,
        force_loops: Optional[int] = None,
    ) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = device
        self.max_seq_len = int(max_seq_len)
        self.force_loops = force_loops
        self.supports_force_loops = bool(getattr(model, "supports_force_loops", False))
        self.is_causal_slm = self.supports_force_loops  # Backwards-compatible alias
        self.use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.eos_token_id = int(tokenizer.eos_token_id)

    def _encode_pair(
        self, context: str, continuation: str
    ) -> Tuple[List[int], List[int]]:
        """Encode `(context, continuation)` preserving exact BPE boundary tokens."""
        if not context:
            ctx_ids = [self.eos_token_id]
            cont_ids = self.tokenizer.encode(continuation, add_special_tokens=False)
            return ctx_ids, cont_ids

        # Standard lm-eval boundary-aware tokenization:
        # strip trailing whitespace from context and attach it to continuation if needed
        whole_ids = self.tokenizer.encode(
            context + continuation, add_special_tokens=False
        )
        ctx_ids = self.tokenizer.encode(context, add_special_tokens=False)

        # Find longest common prefix so continuation tokens are exact
        if len(ctx_ids) < len(whole_ids) and whole_ids[: len(ctx_ids)] == ctx_ids:
            cont_ids = whole_ids[len(ctx_ids) :]
        else:
            cont_ids = self.tokenizer.encode(continuation, add_special_tokens=False)
            if not ctx_ids:
                ctx_ids = [self.eos_token_id]
        return ctx_ids, cont_ids

    @torch.no_grad()
    def _forward_logits(
        self, input_ids: torch.Tensor, force_loops: Optional[int] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loops = self.force_loops if force_loops is None else force_loops
        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.use_amp,
        ):
            if self.supports_force_loops and loops is not None:
                out = self.model(input_ids, return_logits=True, force_loops=loops)
            else:
                out = self.model(input_ids, return_logits=True)
        assert out.logits is not None
        return out.logits.float(), dict(out.metrics)

    @torch.no_grad()
    def score_continuation(
        self,
        context: str,
        continuation: str,
        force_loops: Optional[int] = None,
    ) -> Tuple[float, bool, Dict[str, float]]:
        """Compute `(sum_logprob, is_greedy, metrics)` for `continuation | context`."""
        ctx_ids, cont_ids = self._encode_pair(context, continuation)
        if not cont_ids:
            return 0.0, True, {}

        # Input sequence is (ctx + cont)[:-1]; targets for continuation are cont_ids
        full_ids = (ctx_ids + cont_ids)[-(self.max_seq_len + 1) :]
        inp = full_ids[:-1]
        cont_len = min(len(cont_ids), len(inp))
        target_ids = full_ids[-cont_len:]

        inp_tensor = torch.tensor([inp], dtype=torch.long, device=self.device)
        logits, metrics = self._forward_logits(inp_tensor, force_loops=force_loops)

        # Logits predicting the last `cont_len` tokens
        cont_logits = logits[0, -cont_len:, :]  # (cont_len, V)
        log_probs = F.log_softmax(cont_logits, dim=-1)
        target_t = torch.tensor(target_ids, dtype=torch.long, device=self.device)

        token_lls = log_probs.gather(dim=-1, index=target_t.unsqueeze(-1)).squeeze(-1)
        greedy_ids = cont_logits.argmax(dim=-1)
        is_greedy = bool(torch.equal(greedy_ids, target_t))
        return float(token_lls.sum().item()), is_greedy, metrics

    @torch.no_grad()
    def score_rolling(
        self,
        text: str,
        stride: Optional[int] = None,
        force_loops: Optional[int] = None,
    ) -> float:
        """Compute total rolling log-likelihood of a string over sliding windows."""
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not token_ids:
            return 0.0
        ids = [self.eos_token_id] + token_ids
        window = self.max_seq_len
        step = window if stride is None else max(1, min(window, int(stride)))

        total_ll = 0.0
        prev_end = 1
        n = len(ids)
        while prev_end < n:
            end = min(n, prev_end + step)
            start = max(0, end - window - 1)
            chunk = ids[start:end]
            inp = torch.tensor([chunk[:-1]], dtype=torch.long, device=self.device)
            targets = torch.tensor(chunk[1:], dtype=torch.long, device=self.device)
            logits, _ = self._forward_logits(inp, force_loops=force_loops)
            log_probs = F.log_softmax(logits[0], dim=-1)

            # Only score tokens in [prev_end, end)
            score_count = end - prev_end
            ll_slice = log_probs[-score_count:].gather(
                dim=-1, index=targets[-score_count:].unsqueeze(-1)
            )
            total_ll += float(ll_slice.sum().item())
            prev_end = end

        return total_ll

    @torch.no_grad()
    def generate_until(
        self,
        context: str,
        stop_sequences: Sequence[str] = (),
        max_gen_toks: int = 64,
        force_loops: Optional[int] = None,
    ) -> str:
        """Greedy decode up to `max_gen_toks`, stopping on EOS or any stop string."""
        ctx_ids = self.tokenizer.encode(context, add_special_tokens=False)
        if not ctx_ids:
            ctx_ids = [self.eos_token_id]
        ids = torch.tensor(
            [ctx_ids[-self.max_seq_len :]], dtype=torch.long, device=self.device
        )
        generated: List[int] = []

        for _ in range(max_gen_toks):
            ctx = ids[:, -self.max_seq_len :]
            logits, _ = self._forward_logits(ctx, force_loops=force_loops)
            next_tok = int(logits[0, -1, :].argmax(dim=-1).item())
            if next_tok == self.eos_token_id:
                break
            generated.append(next_tok)
            ids = torch.cat(
                [ids, torch.tensor([[next_tok]], dtype=torch.long, device=self.device)],
                dim=1,
            )
            if stop_sequences:
                decoded = self.tokenizer.decode(generated, skip_special_tokens=True)
                for stop in stop_sequences:
                    if stop and stop in decoded:
                        return decoded.split(stop)[0]

        return self.tokenizer.decode(generated, skip_special_tokens=True)


def run_harness(
    ckpt_path: Path,
    tasks: Sequence[str],
    tokenizer_id: str = "HuggingFaceTB/SmolLM2-135M",
    limit: Optional[int] = None,
    num_fewshot: int = 0,
    force_loops: Optional[int] = None,
    out_json: Optional[Path] = None,
) -> Dict[str, Any]:
    try:
        import lm_eval
        from lm_eval.api.model import LM
    except ImportError as exc:
        raise RuntimeError(
            "lm-evaluation-harness is not installed in .venv.\n"
            "Install it with:\n"
            "  .\\.venv\\Scripts\\pip.exe install lm-eval>=0.4.5\n"
            "Then re-run eval/run_lm_eval.py."
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, meta = load_checkpoint_model(ckpt_path, device)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    max_seq_len = int(cfg.get("model", {}).get("max_seq_len", 2048))
    evaluator = LocalCheckpointEvaluator(
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_seq_len=max_seq_len,
        force_loops=force_loops,
    )

    class _LocalLM(LM):
        def __init__(self) -> None:
            super().__init__()
            self._rank = 0
            self._world_size = 1

        def loglikelihood(self, requests):
            out = []
            for req in requests:
                context, continuation = req.args
                ll, is_greedy, _ = evaluator.score_continuation(context, continuation)
                out.append((ll, is_greedy))
            return out

        def loglikelihood_rolling(self, requests):
            out = []
            for req in requests:
                (text,) = req.args
                ll = evaluator.score_rolling(text)
                out.append((ll,))
            return out

        def generate_until(self, requests):
            out = []
            for req in requests:
                context, gen_kwargs = req.args
                stops = gen_kwargs.get("until", [])
                if isinstance(stops, str):
                    stops = [stops]
                max_toks = int(gen_kwargs.get("max_gen_toks", 64))
                out.append(
                    evaluator.generate_until(
                        context=context,
                        stop_sequences=stops,
                        max_gen_toks=max_toks,
                    )
                )
            return out

    lm_wrapper = _LocalLM()
    eval_results = lm_eval.simple_evaluate(
        model=lm_wrapper,
        tasks=list(tasks),
        num_fewshot=num_fewshot,
        limit=limit,
    )
    summary = {
        "meta": meta,
        "force_loops": force_loops,
        "num_fewshot": num_fewshot,
        "limit": limit,
        "results": eval_results.get("results", {}),
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run lm-evaluation-harness zero-shot benchmarks on a checkpoint."
    )
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument(
        "--tasks",
        type=str,
        default=",".join(DEFAULT_TASKS),
        help="Comma-separated lm-eval task names.",
    )
    parser.add_argument("--tokenizer", type=str, default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--num_fewshot", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force_loops", type=int, default=None)
    parser.add_argument("--out_json", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    summary = run_harness(
        ckpt_path=args.ckpt,
        tasks=tasks,
        tokenizer_id=args.tokenizer,
        limit=args.limit,
        num_fewshot=args.num_fewshot,
        force_loops=args.force_loops,
        out_json=args.out_json,
    )
    print(json.dumps(summary["results"], indent=2))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.exit(main())
