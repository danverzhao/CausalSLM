# Causal-SLM Demo Website (Multi-Server Routing)

A completely standalone website and cloud backend kit located inside `website/` (zero modifications to your training codebase).

Supports:
- **Single-Model & Side-by-Side Comparison modes**
- **Per-model multi-server routing** (e.g., route 135M models to a free Hugging Face CPU Space and larger 1B–7B+ models to Modal serverless GPU)
- **Live SSE token streaming** + **Causal-SLM adaptive loop-depth (`force_loops`) controls & telemetry** (`avg_loops`, `compression_ratio`, `tok/s`, `latency`)
- **Built-in Demo Mode** so you can preview the entire UI immediately with zero backend running

---

## Folder Layout

```text
website/
├── frontend/                  # Pure static HTML/CSS/JS (no npm build step!)
│   ├── index.html
│   ├── styles.css
│   ├── config.js              # Edit default model URLs here
│   └── app.js
├── backend/
│   ├── hf_space/              # Free Hugging Face Docker Space (2 vCPU, $0 forever)
│   │   ├── app.py             # FastAPI server (/health, /models, /generate, /generate/stream)
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   └── modal/                 # Modal Serverless GPU ($30/mo free credits, scale-to-zero)
│       └── modal_app.py
└── scripts/
    └── export_inference_weights.py   # Shrinks ~1.6 GB ckpt -> ~270 MB BF16 inference file
```

---

## 1. Preview the Frontend Locally Right Now (Zero GPU)

Serve the static `website/frontend/` folder with Python's built-in HTTP server (does not touch PyTorch or your GPU):

```powershell
python -m http.server 8000 --directory website/frontend
```

Open `http://localhost:8000`. All models start in **Demo Mode** so you can test single mode, side-by-side comparison, presets, themes, and the **Servers** routing modal immediately.

---

## 2. Export Lightweight Weights (Once Ready to Deploy)

Training checkpoints include FP32 AdamW optimizer states (~1.6 GB). Strip them on CPU to ~270 MB before uploading:

```powershell
.\.venv\Scripts\python.exe website/scripts/export_inference_weights.py `
  --ckpt runs/sanity_causal_slm_1b/ckpt_step_001000.pt `
  --out website/exports/causal_slm_135m.pt `
  --dtype bfloat16
```

Repeat for your Baseline 135M checkpoint (`website/exports/baseline_135m.pt`).

---

## 3. Deploy 135M Models to Hugging Face Free CPU Space ($0 Forever)

1. Upload your exported `.pt` file(s) (`causal_slm_135m.pt`, `baseline_135m.pt`) to a **Hugging Face Model repo** (e.g., `yourname/causal-slm-135m`).
2. Create a new **Hugging Face Space** -> select **Docker (Blank)** -> **CPU basic (2 vCPU, 16 GB RAM, Free)**.
3. Push these files into your Space repo:
   - `website/backend/hf_space/app.py` -> `app.py`
   - `website/backend/hf_space/Dockerfile` -> `Dockerfile`
   - `website/backend/hf_space/requirements.txt` -> `requirements.txt`
   - Copy your repo's `models/` and `losses/` folders into the Space root
   - *(Optional all-in-one mode)*: Copy `website/frontend/` into `frontend/` inside the Space if you want HF to serve the UI too.
4. In Space **Settings -> Variables**, add:
   - `HF_MODEL_REPO` = `yourname/causal-slm-135m`
   - `MODELS_JSON` = `{"causal_slm_135m": {"file": "causal_slm_135m.pt"}, "baseline_135m": {"file": "baseline_135m.pt"}}`
5. Your Space API URL will be:
   `https://<yourname>-<yourspace>.hf.space`

---

## 4. Deploy GPU / Bigger Future Models to Modal ($30/mo Free Credits)

1. Install Modal and log in:
   ```powershell
   pip install modal
   modal setup
   ```
2. Upload your exported weights to the persistent Modal Volume:
   ```powershell
   modal volume put causal-slm-weights website/exports/causal_slm_135m.pt /causal_slm_135m.pt
   ```
3. Deploy from the repo root (scales to zero when idle via `min_containers=0`, `scaledown_window=20`):
   ```powershell
   modal deploy website/backend/modal/modal_app.py
   ```
4. Copy the printed `https://...modal.run` URL.
5. *(Recommended)* Set a monthly billing limit in the Modal dashboard so you stay inside the free $30/month credits.

---

## 5. Host Your Custom Frontend for Free & Connect Multiple Servers

Deploy `website/frontend/` to **Cloudflare Pages**, **Vercel**, **Netlify**, or **GitHub Pages** (literally drag-and-drop or point at `website/frontend/`—no build command needed).

Then edit `website/frontend/config.js` (or click **Servers** in the top bar of the live website) to route each model to its own server:

```js
export const DEFAULT_MODELS = [
  {
    id: "causal-slm-135m",
    name: "Causal-SLM 135M",
    modelKey: "causal_slm_135m",
    provider: "HF Space (CPU)",
    baseUrl: "https://<yourname>-<yourspace>.hf.space",
    supportsLoops: true,
  },
  {
    id: "baseline-135m",
    name: "Baseline Transformer 135M",
    modelKey: "baseline_135m",
    provider: "HF Space (CPU)",
    baseUrl: "https://<yourname>-<yourspace>.hf.space",
    supportsLoops: false,
  },
  {
    id: "future-gpu-model",
    name: "Bigger Model (GPU)",
    modelKey: "big_model",
    provider: "Modal (T4 GPU)",
    baseUrl: "https://<yourworkspace>--causal-slm-demo-api-fastapi-app.modal.run",
    supportsLoops: true,
  },
];
```
