r"""Stage and deploy the free Hugging Face Static Space for the Causal-SLM website.

Hugging Face Static Spaces are $0 forever for all accounts (no PRO needed).
Does NOT modify any existing project files outside `website/`.

Usage:
    # 1) Stage local static bundle (offline):
    .\.venv\Scripts\python.exe website/scripts/deploy_hf_static_space.py --space-name causal-slm-demo --stage-only

    # 2) Deploy to Hugging Face Static Space:
    .\.venv\Scripts\python.exe website/scripts/deploy_hf_static_space.py --space-name causal-slm-demo --upload-only
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

SCRIPT_DIR = Path(__file__).resolve().parent
WEBSITE_DIR = SCRIPT_DIR.parent
FRONTEND_DIR = WEBSITE_DIR / "frontend"
STATIC_BUNDLE_DIR = WEBSITE_DIR / "hf_static_bundle"

STATIC_README = """---
title: Causal-SLM Demo
emoji: 🧠
colorFrom: blue
colorTo: purple
sdk: static
pinned: false
---

# Causal-SLM Demo Playground

Interactive multi-server playground for **Causal-SLM 135M** and **Baseline Transformer 135M**.
Click **Servers** in the left bar to connect your Modal GPU endpoint (or any FastAPI inference server).
"""


def stage_static_bundle() -> Path:
    if STATIC_BUNDLE_DIR.exists():
        shutil.rmtree(STATIC_BUNDLE_DIR)
    STATIC_BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    for fname in ("index.html", "styles.css", "app.js", "config.js"):
        shutil.copy2(FRONTEND_DIR / fname, STATIC_BUNDLE_DIR / fname)

    (STATIC_BUNDLE_DIR / "README.md").write_text(STATIC_README, encoding="utf-8")
    print(f"Staged Static Space bundle at: {STATIC_BUNDLE_DIR}")
    return STATIC_BUNDLE_DIR


def upload_static_space(space_name: str, private: bool = False) -> None:
    from huggingface_hub import HfApi, get_token

    token = get_token()
    if not token:
        raise RuntimeError(
            "No Hugging Face token found. Run: "
            'python -c "from huggingface_hub import login; login()"'
        )
    if not STATIC_BUNDLE_DIR.is_dir():
        raise FileNotFoundError(f"Static bundle not staged: {STATIC_BUNDLE_DIR}")

    api = HfApi(token=token)
    username = api.whoami()["name"]
    space_repo_id = f"{username}/{space_name}"

    print(f"Signed in as: {username}")
    print(f"Creating/checking free Static Space: {space_repo_id}")
    api.create_repo(
        repo_id=space_repo_id,
        repo_type="space",
        space_sdk="static",
        private=private,
        exist_ok=True,
    )

    print(f"Uploading static site from {STATIC_BUNDLE_DIR} -> {space_repo_id}...")
    api.upload_folder(
        folder_path=str(STATIC_BUNDLE_DIR),
        repo_id=space_repo_id,
        repo_type="space",
        commit_message="Deploy Causal-SLM static web frontend",
    )

    space_slug = f"{username}-{space_name}".lower().replace("_", "-")
    info = api.space_info(space_repo_id)
    direct_url = getattr(info, "host", None) or f"https://{space_slug}.static.hf.space"
    print("\n=== STATIC SPACE DEPLOYED ===")
    print(f"Space Page : https://huggingface.co/spaces/{space_repo_id}")
    print(f"Direct URL : {direct_url}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage and deploy HF Static Space.")
    parser.add_argument("--space-name", default="causal-slm-demo")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument("--upload-only", action="store_true")
    args = parser.parse_args()

    if not args.upload_only:
        stage_static_bundle()
    if not args.stage_only:
        upload_static_space(args.space_name, private=args.private)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
