"""Modal serverless inference server for Causal-SLM and future larger models.

Defaults to **CPU** (no payment method required on Modal's free $30/mo Starter tier,
good for ~1,500 ten-minute demos/month on 135M models!). Set `MODAL_GPU=T4` (or `L4`)
later if you add a payment method for faster GPU inference or bigger 3B-7B+ models.

Auto-pulls `causal_slm_135m.pt` directly from your public Hugging Face repo
(`Dizzy6201/causal-slm-demo-weights`) into the persistent Modal Volume `/weights`
on first run—no second upload needed!

Deploy from the repository root:
    .\\website\\.modal-venv\\Scripts\\modal.exe deploy website/backend/modal/modal_app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
HF_BACKEND_DIR = REPO_ROOT / "website" / "backend" / "hf_space"

# Default None = CPU (no payment method required on Modal!).
# Set env MODAL_GPU=T4 or L4 later if you add a card for larger models.
GPU_TYPE = os.getenv("MODAL_GPU", "").strip() or None

HF_MODEL_REPO = os.getenv("HF_MODEL_REPO", "Dizzy6201/causal-slm-demo-weights")
DEFAULT_MODELS_JSON = os.getenv(
    "MODELS_JSON",
    json.dumps(
        {
            "causal_slm_135m": {"file": "causal_slm_135m.pt"},
            "baseline_135m": {"file": "baseline_135m.pt"},
        }
    ),
)

app = modal.App("causal-slm-demo-api")
weights_volume = modal.Volume.from_name("causal-slm-weights", create_if_missing=True)

base_image = modal.Image.debian_slim(python_version="3.11")
if GPU_TYPE:
    base_image = base_image.pip_install("torch>=2.3.0")
else:
    # CPU-only PyTorch wheel: much smaller image & faster cold starts
    base_image = base_image.pip_install(
        "torch>=2.3.0",
        extra_index_url="https://download.pytorch.org/whl/cpu",
    )

image = (
    base_image.pip_install(
        "fastapi>=0.115.0",
        "pydantic>=2.7.0",
        "transformers>=4.44.0",
        "huggingface-hub>=0.24.0",
        "pyyaml>=6.0.1",
    )
    .add_local_dir(str(REPO_ROOT / "models"), remote_path="/app/models")
    .add_local_dir(str(REPO_ROOT / "losses"), remote_path="/app/losses")
    .add_local_file(str(HF_BACKEND_DIR / "app.py"), remote_path="/app/app.py")
)


@app.function(
    image=image,
    gpu=GPU_TYPE,
    cpu=2.0,
    memory=4096,
    volumes={"/weights": weights_volume},
    min_containers=0,
    scaledown_window=20,
    timeout=300,
    env={
        "PROVIDER_NAME": f"modal-{GPU_TYPE or 'cpu'}",
        "WEIGHTS_DIR": "/weights",
        "HF_HOME": "/weights/.hf_cache",
        "HF_MODEL_REPO": HF_MODEL_REPO,
        "MODELS_JSON": DEFAULT_MODELS_JSON,
        "TOKENIZER_ID": "HuggingFaceTB/SmolLM2-135M",
        "ALLOW_ORIGINS": "*",
        "TOKENIZERS_PARALLELISM": "false",
    },
)
@modal.asgi_app()
def fastapi_app():
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")
    from app import app as web_app

    return web_app
