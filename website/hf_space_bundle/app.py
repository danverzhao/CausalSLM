"""FastAPI inference server for Hugging Face Spaces (or local CPU/GPU hosting).

Supports multiple checkpoints in one container (each ~270 MB in BF16 for 135M models),
SSE token streaming, Causal-SLM `force_loops` override, and live telemetry reporting.

API Contract (shared with website/backend/modal/modal_app.py):
  GET  /health
  GET  /models
  POST /generate
  POST /generate/stream   (Server-Sent Events)
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

# Allow importing repo `models/` and `losses/` whether deployed standalone (copied
# into the Space root) or run locally directly from `website/backend/hf_space/`.
THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent.parent
for candidate in (THIS_DIR, REPO_ROOT):
    if (candidate / "models").is_dir() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from models.baseline import BaselineConfig, BaselineTransformer
from models.causal_slm import CausalSLM, CausalSLMConfig

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

PROVIDER_NAME = os.getenv("PROVIDER_NAME", "hf-space")
TOKENIZER_ID = os.getenv("TOKENIZER_ID", "HuggingFaceTB/SmolLM2-135M")
WEIGHTS_DIR = Path(os.getenv("WEIGHTS_DIR", str(THIS_DIR / "weights")))
HF_MODEL_REPO = os.getenv("HF_MODEL_REPO", "").strip()
MODELS_JSON = os.getenv("MODELS_JSON", "").strip()
ALLOW_ORIGINS = [
    o.strip() for o in os.getenv("ALLOW_ORIGINS", "*").split(",") if o.strip()
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BF16_AMP = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()


def build_model_from_config(cfg: Dict[str, Any]) -> nn.Module:
    model_type = str(cfg.get("model_type", "baseline")).lower()
    model_cfg = cfg.get("model", {})
    if model_type == "baseline":
        return BaselineTransformer(BaselineConfig.from_dict(model_cfg))
    if model_type == "causal_slm":
        return CausalSLM(CausalSLMConfig.from_dict(model_cfg))
    raise ValueError(f"Unsupported model_type: {model_type!r}")


class GenerateRequest(BaseModel):
    model: Optional[str] = Field(
        default=None,
        description="Registered model key (defaults to first loaded model).",
    )
    prompt: str = Field(..., min_length=1, max_length=8000)
    max_new_tokens: int = Field(default=96, ge=1, le=512)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_k: int = Field(default=40, ge=0, le=500)
    force_loops: Optional[int] = Field(default=None, ge=1, le=8)
    seed: Optional[int] = Field(default=None)


class ModelRegistry:
    """Thread-safe lazy loader for one or more local/HF-Hub checkpoints."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tokenizer: Any = None
        self._specs: Dict[str, Dict[str, Any]] = {}
        self._loaded: Dict[str, Dict[str, Any]] = {}
        self._discover_specs()

    def _discover_specs(self) -> None:
        # 1) Explicit JSON map via env var:
        #    MODELS_JSON='{"causal_slm_135m": {"file": "causal_slm_135m.pt"}, ...}'
        if MODELS_JSON:
            parsed = json.loads(MODELS_JSON)
            for key, val in parsed.items():
                if isinstance(val, str):
                    self._specs[key] = {"file": val}
                else:
                    self._specs[key] = dict(val)
            return

        # 2) Auto-discover *.pt files inside WEIGHTS_DIR
        if WEIGHTS_DIR.is_dir():
            for pt_file in sorted(WEIGHTS_DIR.glob("*.pt")):
                self._specs[pt_file.stem] = {"file": str(pt_file)}

    def list_keys(self) -> list[str]:
        return list(self._specs.keys())

    def get_tokenizer(self):
        if self._tokenizer is None:
            with self._lock:
                if self._tokenizer is None:
                    self._tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
        return self._tokenizer

    def _resolve_checkpoint_path(self, key: str) -> Path:
        spec = self._specs[key]
        raw_path = Path(spec["file"])
        if raw_path.is_file():
            return raw_path

        local_candidate = WEIGHTS_DIR / raw_path.name
        if local_candidate.is_file():
            return local_candidate

        repo_id = spec.get("hf_repo") or HF_MODEL_REPO
        if repo_id:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=spec.get("hf_filename") or raw_path.name,
                token=os.getenv("HF_TOKEN") or None,
            )
            return Path(downloaded)

        raise FileNotFoundError(
            f"Checkpoint for model {key!r} not found at {raw_path} or {local_candidate}, "
            "and HF_MODEL_REPO is not set."
        )

    def get_model(self, requested_key: Optional[str]) -> tuple[str, Dict[str, Any]]:
        if not self._specs:
            raise HTTPException(
                status_code=503,
                detail=(
                    "No model checkpoints configured. Place exported .pt files in "
                    f"{WEIGHTS_DIR} or set MODELS_JSON / HF_MODEL_REPO."
                ),
            )

        key = requested_key if requested_key in self._specs else None
        if requested_key and key is None:
            raise HTTPException(
                status_code=404,
                detail=f"Model {requested_key!r} not found. Available: {self.list_keys()}",
            )
        if key is None:
            key = next(iter(self._specs.keys()))

        if key in self._loaded:
            return key, self._loaded[key]

        with self._lock:
            if key in self._loaded:
                return key, self._loaded[key]

            ckpt_path = self._resolve_checkpoint_path(key)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg = ckpt["config"]
            model = build_model_from_config(cfg)
            state_dict = ckpt.get("model_state_dict") or ckpt.get("state_dict")
            if state_dict is None:
                raise RuntimeError(f"Checkpoint {ckpt_path} missing model_state_dict.")
            model.load_state_dict(state_dict)

            if DEVICE.type == "cuda" and USE_BF16_AMP:
                model = model.to(device=DEVICE, dtype=torch.bfloat16)
            else:
                # Keep FP32 on CPU for broad operator compatibility & stability
                model = model.to(device=DEVICE, dtype=torch.float32)
            model.eval()

            entry = {
                "model": model,
                "model_type": str(cfg.get("model_type", "baseline")).lower(),
                "step": ckpt.get("step"),
                "tokens_seen": ckpt.get("tokens_seen"),
                "gen_lock": threading.Lock(),
            }
            self._loaded[key] = entry
            return key, entry


registry = ModelRegistry()
app = FastAPI(title="Causal-SLM Inference API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOW_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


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
def iter_generate_tokens(
    entry: Dict[str, Any], req: GenerateRequest
) -> Iterator[Dict[str, Any]]:
    model: nn.Module = entry["model"]
    model_type: str = entry["model_type"]
    tokenizer = registry.get_tokenizer()

    if req.seed is not None:
        torch.manual_seed(int(req.seed))

    prompt_ids = tokenizer.encode(req.prompt, add_special_tokens=False)
    if not prompt_ids:
        prompt_ids = [int(tokenizer.eos_token_id)]

    ids = torch.tensor([prompt_ids], dtype=torch.long, device=DEVICE)
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None
    max_seq_len = int(getattr(getattr(model, "config", None), "max_seq_len", 2048))

    generated_ids: list[int] = []
    prev_decoded = ""
    last_telemetry: Optional[Dict[str, float]] = None
    t0 = time.perf_counter()

    with entry["gen_lock"]:
        for step in range(1, req.max_new_tokens + 1):
            ctx = ids[:, -max_seq_len:]
            forward_kwargs: Dict[str, Any] = {"return_logits": True}
            if model_type == "causal_slm" and req.force_loops is not None:
                forward_kwargs["force_loops"] = int(req.force_loops)

            with torch.amp.autocast(
                device_type=DEVICE.type,
                dtype=torch.bfloat16,
                enabled=USE_BF16_AMP,
            ):
                out = model(ctx, **forward_kwargs)
                next_logits = out.logits[:, -1, :].float()

            last_telemetry = _extract_telemetry(out)
            next_tok = _sample_next_token(next_logits, req.temperature, req.top_k)
            tok_int = int(next_tok.item())

            if eos_id is not None and tok_int == eos_id:
                break

            ids = torch.cat([ids, next_tok], dim=1)
            generated_ids.append(tok_int)

            # Incremental decode preserving multi-byte UTF-8 & spacing cleanly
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
        "full_text": req.prompt + prev_decoded,
        "tokens_generated": len(generated_ids),
        "elapsed_sec": round(elapsed, 4),
        "tok_per_sec": round(len(generated_ids) / elapsed, 2),
        "telemetry": last_telemetry,
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "provider": PROVIDER_NAME,
        "device": str(DEVICE),
        "models": registry.list_keys(),
    }


@app.get("/models")
def list_models() -> Dict[str, Any]:
    return {"models": registry.list_keys(), "provider": PROVIDER_NAME}


@app.post("/generate")
def generate(req: GenerateRequest) -> Dict[str, Any]:
    key, entry = registry.get_model(req.model)
    final_payload: Dict[str, Any] = {}
    for item in iter_generate_tokens(entry, req):
        if item["event"] == "done":
            final_payload = item
    return {
        "model": key,
        "provider": PROVIDER_NAME,
        "prompt": req.prompt,
        "generated_text": final_payload.get("generated_text", ""),
        "full_text": final_payload.get("full_text", req.prompt),
        "tokens_generated": final_payload.get("tokens_generated", 0),
        "elapsed_sec": final_payload.get("elapsed_sec", 0.0),
        "tok_per_sec": final_payload.get("tok_per_sec", 0.0),
        "telemetry": final_payload.get("telemetry"),
    }


@app.post("/generate/stream")
def generate_stream(req: GenerateRequest) -> StreamingResponse:
    key, entry = registry.get_model(req.model)

    def sse_events() -> Iterator[str]:
        try:
            for item in iter_generate_tokens(entry, req):
                ev = item.pop("event")
                item["model"] = key
                yield f"event: {ev}\ndata: {json.dumps(item)}\n\n"
        except Exception as exc:  # pragma: no cover
            err = json.dumps({"error": str(exc)})
            yield f"event: error\ndata: {err}\n\n"

    return StreamingResponse(
        sse_events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Optional all-in-one mode: if a `frontend/` directory is placed next to app.py,
# serve it at `/` while keeping `/health`, `/models`, `/generate*` active.
FRONTEND_DIR = THIS_DIR / "frontend"
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
