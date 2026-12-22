r"""Zero-dependency local CPU-only preview server for the Causal-SLM website.

Serves BOTH:
  - The frontend UI (`website/frontend/`) at http://127.0.0.1:7860/
  - The inference API (`/health`, `/models`, `/generate`, `/generate/stream`)
    using ONLY Python stdlib + PyTorch/Transformers already in `.venv`
    (no `fastapi` or `uvicorn` install required).

GPU SAFETY:
  Forces `CUDA_VISIBLE_DEVICES=""` BEFORE importing torch so this server can
  NEVER allocate VRAM or interfere with a live GPU training run.

Usage:
    .\.venv\Scripts\python.exe website/scripts/local_cpu_server.py
Then open http://127.0.0.1:7860 in your browser, click "Servers" in the left
bar, and set Causal-SLM 135M's Server Base URL to: http://127.0.0.1:7860
"""

from __future__ import annotations

import os

# Hard-disable CUDA before torch is imported so active GPU training is untouched.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import mimetypes
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterator, Optional
from urllib.parse import urlparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
WEBSITE_DIR = SCRIPT_DIR.parent
REPO_ROOT = WEBSITE_DIR.parent
FRONTEND_DIR = WEBSITE_DIR / "frontend"
DEFAULT_WEIGHTS_DIR = WEBSITE_DIR / "exports"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.baseline import BaselineConfig, BaselineTransformer
from models.causal_slm import CausalSLM, CausalSLMConfig


def build_model_from_config(cfg: Dict[str, Any]) -> nn.Module:
    model_type = str(cfg.get("model_type", "baseline")).lower()
    model_cfg = cfg.get("model", {})
    if model_type == "baseline":
        return BaselineTransformer(BaselineConfig.from_dict(model_cfg))
    if model_type == "causal_slm":
        return CausalSLM(CausalSLMConfig.from_dict(model_cfg))
    raise ValueError(f"Unsupported model_type: {model_type!r}")


class LocalModelRegistry:
    def __init__(self, weights_dir: Path, tokenizer_id: str) -> None:
        self.weights_dir = weights_dir
        self.tokenizer_id = tokenizer_id
        self._lock = threading.Lock()
        self._tokenizer: Any = None
        self._loaded: Dict[str, Dict[str, Any]] = {}

    def list_keys(self) -> list[str]:
        if not self.weights_dir.is_dir():
            return []
        return [p.stem for p in sorted(self.weights_dir.glob("*.pt"))]

    def get_tokenizer(self):
        if self._tokenizer is None:
            with self._lock:
                if self._tokenizer is None:
                    try:
                        self._tokenizer = AutoTokenizer.from_pretrained(
                            self.tokenizer_id, local_files_only=True
                        )
                    except Exception:
                        self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_id)
        return self._tokenizer

    def get_model(self, requested_key: Optional[str]) -> tuple[str, Dict[str, Any]]:
        keys = self.list_keys()
        if not keys:
            raise FileNotFoundError(f"No .pt files found in {self.weights_dir}")

        if requested_key and requested_key in keys:
            key = requested_key
        elif requested_key:
            raise KeyError(f"Model {requested_key!r} not found. Available: {keys}")
        else:
            key = keys[0]

        if key in self._loaded:
            return key, self._loaded[key]

        with self._lock:
            if key in self._loaded:
                return key, self._loaded[key]
            ckpt_path = self.weights_dir / f"{key}.pt"
            print(f"[local_cpu_server] Loading {ckpt_path.name} on CPU...", flush=True)
            t0 = time.perf_counter()
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg = ckpt["config"]
            model = build_model_from_config(cfg)
            state_dict = ckpt.get("model_state_dict") or ckpt.get("state_dict")
            model.load_state_dict(state_dict)
            model = model.to(device=torch.device("cpu"), dtype=torch.float32)
            model.eval()
            print(
                f"[local_cpu_server] Loaded {key} ({cfg.get('model_type')}) in "
                f"{time.perf_counter() - t0:.2f}s on CPU.",
                flush=True,
            )
            entry = {
                "model": model,
                "model_type": str(cfg.get("model_type", "baseline")).lower(),
                "gen_lock": threading.Lock(),
            }
            self._loaded[key] = entry
            return key, entry


def _sample_next_token(
    logits: torch.Tensor, temperature: float, top_k: int
) -> torch.Tensor:
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    scaled = logits / float(temperature)
    if top_k > 0 and top_k < scaled.shape[-1]:
        top_vals, _ = torch.topk(scaled, top_k, dim=-1)
        thresh = top_vals[:, -1:].expand_as(scaled)
        scaled = scaled.masked_fill(scaled < thresh, float("-inf"))
    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def _extract_telemetry(out: Any) -> Optional[Dict[str, float]]:
    metrics = getattr(out, "metrics", None) or {}
    keep = {}
    for k in ("avg_loops", "loops_executed", "compression_ratio", "boundary_rate"):
        if k in metrics:
            keep[k] = float(metrics[k])
    return keep or None


@torch.no_grad()
def iter_generate(
    registry: LocalModelRegistry,
    entry: Dict[str, Any],
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    force_loops: Optional[int],
    seed: Optional[int],
) -> Iterator[Dict[str, Any]]:
    model: nn.Module = entry["model"]
    model_type: str = entry["model_type"]
    tokenizer = registry.get_tokenizer()

    if seed is not None:
        torch.manual_seed(int(seed))

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if not prompt_ids:
        prompt_ids = [int(tokenizer.eos_token_id)]

    ids = torch.tensor([prompt_ids], dtype=torch.long, device=torch.device("cpu"))
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None
    max_seq_len = int(getattr(getattr(model, "config", None), "max_seq_len", 2048))

    generated_ids: list[int] = []
    prev_decoded = ""
    last_telemetry: Optional[Dict[str, float]] = None
    t0 = time.perf_counter()

    with entry["gen_lock"]:
        for step in range(1, max_new_tokens + 1):
            ctx = ids[:, -max_seq_len:]
            kwargs: Dict[str, Any] = {"return_logits": True}
            if model_type == "causal_slm" and force_loops is not None:
                kwargs["force_loops"] = int(force_loops)

            out = model(ctx, **kwargs)
            next_logits = out.logits[:, -1, :].float()
            last_telemetry = _extract_telemetry(out)

            next_tok = _sample_next_token(next_logits, temperature, top_k)
            tok_int = int(next_tok.item())
            if eos_id is not None and tok_int == eos_id:
                break

            ids = torch.cat([ids, next_tok], dim=1)
            generated_ids.append(tok_int)

            decoded_so_far = tokenizer.decode(generated_ids, skip_special_tokens=True)
            delta = decoded_so_far[len(prev_decoded) :]
            prev_decoded = decoded_so_far

            yield {
                "event": "token",
                "token": delta,
                "step": step,
                "telemetry": last_telemetry,
            }

    elapsed = max(time.perf_counter() - t0, 1e-6)
    yield {
        "event": "done",
        "generated_text": prev_decoded,
        "full_text": prompt + prev_decoded,
        "tokens_generated": len(generated_ids),
        "elapsed_sec": round(elapsed, 4),
        "tok_per_sec": round(len(generated_ids) / elapsed, 2),
        "telemetry": last_telemetry,
    }


def make_handler(registry: LocalModelRegistry):
    class DemoHandler(BaseHTTPRequestHandler):
        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.end_headers()

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "provider": "local-cpu",
                        "device": "cpu",
                        "models": registry.list_keys(),
                    },
                )
                return
            if path == "/models":
                self._send_json(
                    200, {"models": registry.list_keys(), "provider": "local-cpu"}
                )
                return

            # Static frontend files
            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            target = (FRONTEND_DIR / rel).resolve()
            if not str(target).startswith(str(FRONTEND_DIR.resolve())) or not target.is_file():
                self._send_json(404, {"detail": f"Not found: {path}"})
                return

            ctype, _ = mimetypes.guess_type(str(target))
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path not in ("/generate", "/generate/stream"):
                self._send_json(404, {"detail": f"Unknown endpoint: {path}"})
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                req = json.loads(raw.decode("utf-8"))
                prompt = str(req.get("prompt", ""))
                if not prompt:
                    self._send_json(400, {"detail": "prompt is required"})
                    return
                max_new_tokens = max(1, min(512, int(req.get("max_new_tokens", 96))))
                temperature = max(0.0, min(2.0, float(req.get("temperature", 0.7))))
                top_k = max(0, min(500, int(req.get("top_k", 40))))
                force_loops = req.get("force_loops")
                force_loops = int(force_loops) if force_loops is not None else None
                seed = req.get("seed")
                key, entry = registry.get_model(req.get("model"))
            except KeyError as exc:
                self._send_json(404, {"detail": str(exc)})
                return
            except Exception as exc:
                self._send_json(400, {"detail": str(exc)})
                return

            if path == "/generate":
                final_payload: Dict[str, Any] = {}
                for item in iter_generate(
                    registry, entry, prompt, max_new_tokens, temperature, top_k, force_loops, seed
                ):
                    if item["event"] == "done":
                        final_payload = item
                self._send_json(
                    200,
                    {
                        "model": key,
                        "provider": "local-cpu",
                        "prompt": prompt,
                        "generated_text": final_payload.get("generated_text", ""),
                        "full_text": final_payload.get("full_text", prompt),
                        "tokens_generated": final_payload.get("tokens_generated", 0),
                        "elapsed_sec": final_payload.get("elapsed_sec", 0.0),
                        "tok_per_sec": final_payload.get("tok_per_sec", 0.0),
                        "telemetry": final_payload.get("telemetry"),
                    },
                )
                return

            # SSE streaming
            self.send_response(200)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                for item in iter_generate(
                    registry, entry, prompt, max_new_tokens, temperature, top_k, force_loops, seed
                ):
                    ev = item.pop("event")
                    item["model"] = key
                    chunk = f"event: {ev}\ndata: {json.dumps(item)}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                err_chunk = f"event: error\ndata: {json.dumps({'error': str(exc)})}\n\n".encode("utf-8")
                try:
                    self.wfile.write(err_chunk)
                    self.wfile.flush()
                except Exception:
                    pass

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stdout.write(f"[local_cpu_server] {fmt % args}\n")
            sys.stdout.flush()

    return DemoHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="Local CPU-only Causal-SLM website server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    parser.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=4,
        help="Cap PyTorch CPU threads so background GPU training dataloader isn't starved.",
    )
    args = parser.parse_args()

    torch.set_num_threads(max(1, int(args.cpu_threads)))
    registry = LocalModelRegistry(args.weights_dir, args.tokenizer)

    print(f"[local_cpu_server] CUDA visible: {torch.cuda.is_available()} (forced CPU-only)")
    print(f"[local_cpu_server] Weights dir : {args.weights_dir}")
    print(f"[local_cpu_server] Models found: {registry.list_keys()}")
    print(f"[local_cpu_server] Open website: http://{args.host}:{args.port}")

    server = ThreadingHTTPServer((args.host, args.port), make_handler(registry))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[local_cpu_server] Shutting down.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
