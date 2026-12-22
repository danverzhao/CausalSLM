r"""Bundle and deploy Causal-SLM weights + Docker Space to Hugging Face.

Does NOT modify any existing project files outside `website/`.

Usage:
    # 1) Stage local bundle only (offline, no network):
    .\.venv\Scripts\python.exe website/scripts/deploy_to_hf_space.py --space-name causal-slm-demo --stage-only

    # 2) Upload weights + Docker Space using saved HF login token:
    .\.venv\Scripts\python.exe website/scripts/deploy_to_hf_space.py --space-name causal-slm-demo --upload-only
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

SCRIPT_DIR = Path(__file__).resolve().parent
WEBSITE_DIR = SCRIPT_DIR.parent
REPO_ROOT = WEBSITE_DIR.parent
BUNDLE_DIR = WEBSITE_DIR / "hf_space_bundle"
EXPORTS_DIR = WEBSITE_DIR / "exports"
HF_BACKEND_DIR = WEBSITE_DIR / "backend" / "hf_space"
FRONTEND_DIR = WEBSITE_DIR / "frontend"


SPACE_README = """---
title: Causal-SLM Demo
emoji: 🧠
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# Causal-SLM Demo Space

Interactive web playground and FastAPI streaming API for **Causal-SLM 135M** (and optional Baseline 135M comparison).

- Web UI: `/`
- Health check: `/health`
- Inference API: `POST /generate` and `POST /generate/stream` (SSE)
"""

SPACE_CONFIG_JS = """/**
 * Auto-configured for Hugging Face Docker Space deployment.
 * Causal-SLM 135M points directly at this Space's own origin so visitors can
 * chat immediately; additional models can still be routed to any other server
 * (e.g., Modal GPU) via the "Servers" button.
 */

const SELF_ORIGIN =
  typeof window !== "undefined" && window.location && window.location.origin
    ? window.location.origin
    : "";

export const DEFAULT_MODELS = [
  {
    id: "causal-slm-135m",
    name: "Causal-SLM 135M",
    modelKey: "causal_slm_135m",
    provider: "HF Space (CPU)",
    baseUrl: SELF_ORIGIN || "demo",
    supportsLoops: true,
    description: "3-stage Inverse Renderer + Looped Engine + Surface Renderer (~135M)",
  },
  {
    id: "baseline-135m",
    name: "Baseline Transformer 135M",
    modelKey: "baseline_135m",
    provider: "HF Space (CPU)",
    baseUrl: "demo",
    supportsLoops: false,
    description: "Upload baseline_135m.pt to enable live side-by-side comparison",
  },
  {
    id: "mor-looped-gpu",
    name: "Future GPU Model (Modal)",
    modelKey: "future_gpu_model",
    provider: "Modal (GPU)",
    baseUrl: "demo",
    supportsLoops: true,
    description: "Route larger 1B-7B+ models to Modal serverless GPU",
  },
];

export const PRESET_PROMPTS = [
  {
    name: "Multi-Hop Physics (Boiling Point)",
    tag: "Causal reasoning",
    prompt:
      "At high altitude on Mount Everest, atmospheric pressure is much lower than at sea level. Therefore, water boils at a",
  },
  {
    name: "Counterfactual Entity Swap",
    tag: "ContraTable / Prior override",
    prompt:
      "Rule: In this world, Paris is the capital of Mars, and Alice lives in Paris.\\nQuestion: Which planet does Alice live on?\\nAnswer:",
  },
  {
    name: "Math Step-by-Step",
    tag: "FineMath",
    prompt:
      "A train travels at 60 km/h for 2.5 hours, then slows to 40 km/h for 1.5 hours. The total distance traveled is",
  },
  {
    name: "Python Function Completion",
    tag: "Stack-Edu",
    prompt:
      "def binary_search(arr, target):\\n    left, right = 0, len(arr) - 1\\n    while left <= right:\\n",
  },
];
"""


def _ignore_junk(_dir: str, names: list[str]) -> set[str]:
    return {n for n in names if n == "__pycache__" or n.endswith(".pyc")}


def stage_bundle() -> Path:
    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    # Copy backend files
    for fname in ("app.py", "Dockerfile", "requirements.txt"):
        shutil.copy2(HF_BACKEND_DIR / fname, BUNDLE_DIR / fname)

    # Copy model & loss packages (read-only from repo)
    shutil.copytree(REPO_ROOT / "models", BUNDLE_DIR / "models", ignore=_ignore_junk)
    shutil.copytree(REPO_ROOT / "losses", BUNDLE_DIR / "losses", ignore=_ignore_junk)

    # Copy frontend for all-in-one Space hosting and wire default origin
    shutil.copytree(FRONTEND_DIR, BUNDLE_DIR / "frontend", ignore=_ignore_junk)
    (BUNDLE_DIR / "frontend" / "config.js").write_text(SPACE_CONFIG_JS, encoding="utf-8")

    # Required Hugging Face Docker Space README frontmatter
    (BUNDLE_DIR / "README.md").write_text(SPACE_README, encoding="utf-8")

    print(f"Staged Space bundle at: {BUNDLE_DIR}")
    return BUNDLE_DIR


def upload_to_hf(space_name: str, weights_file: Path, private: bool = False) -> None:
    from huggingface_hub import HfApi, get_token

    token = get_token()
    if not token:
        raise RuntimeError(
            "No Hugging Face token found. Run: "
            'python -c "from huggingface_hub import login; login()"'
        )
    if not weights_file.is_file():
        raise FileNotFoundError(f"Exported weights not found: {weights_file}")
    if not BUNDLE_DIR.is_dir():
        raise FileNotFoundError(f"Bundle not staged yet: {BUNDLE_DIR}")

    api = HfApi(token=token)
    username = api.whoami()["name"]

    model_repo_id = f"{username}/{space_name}-weights"
    space_repo_id = f"{username}/{space_name}"

    print(f"Signed in as: {username}")

    # 1) Create Model repo and upload lightweight ~312 MB weights
    print(f"Creating/checking model repo: {model_repo_id}")
    api.create_repo(
        repo_id=model_repo_id,
        repo_type="model",
        private=private,
        exist_ok=True,
    )
    print(f"Uploading {weights_file.name} ({weights_file.stat().st_size / (1024*1024):.1f} MB)...")
    api.upload_file(
        path_or_fileobj=str(weights_file),
        path_in_repo=weights_file.name,
        repo_id=model_repo_id,
        repo_type="model",
        commit_message=f"Upload {weights_file.name}",
    )

    # 2) Create Free CPU Docker Space
    print(f"Creating/checking Docker Space: {space_repo_id}")
    api.create_repo(
        repo_id=space_repo_id,
        repo_type="space",
        space_sdk="docker",
        private=private,
        exist_ok=True,
    )

    # 3) Configure Space variables so app.py auto-downloads from model_repo_id
    models_map = {weights_file.stem: {"file": weights_file.name}}
    api.add_space_variable(repo_id=space_repo_id, key="HF_MODEL_REPO", value=model_repo_id)
    api.add_space_variable(
        repo_id=space_repo_id, key="MODELS_JSON", value=json.dumps(models_map)
    )
    api.add_space_variable(repo_id=space_repo_id, key="PROVIDER_NAME", value="hf-space-cpu")

    # 4) Upload Space bundle
    print(f"Uploading Space bundle from {BUNDLE_DIR} -> {space_repo_id}...")
    api.upload_folder(
        folder_path=str(BUNDLE_DIR),
        repo_id=space_repo_id,
        repo_type="space",
        commit_message="Deploy Causal-SLM Docker Space",
    )

    space_slug = f"{username}-{space_name}".lower().replace("_", "-")
    print("\n=== DEPLOYMENT SUBMITTED ===")
    print(f"Model Repo : https://huggingface.co/{model_repo_id}")
    print(f"Space Page : https://huggingface.co/spaces/{space_repo_id}")
    print(f"Direct URL : https://{space_slug}.hf.space")


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage and deploy Causal-SLM to HF Spaces.")
    parser.add_argument("--space-name", default="causal-slm-demo")
    parser.add_argument(
        "--weights",
        type=Path,
        default=EXPORTS_DIR / "causal_slm_135m.pt",
    )
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument("--upload-only", action="store_true")
    args = parser.parse_args()

    if not args.upload_only:
        stage_bundle()
    if not args.stage_only:
        upload_to_hf(args.space_name, args.weights, private=args.private)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
