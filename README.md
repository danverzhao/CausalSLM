# CausalSLM — Structural Causal Small Language Model

![CausalSLM Architecture](docs/causalslm_architecture.png)

An end-to-end research, training, evaluation, and web deployment codebase exploring the integration of **Structural Causal Modeling (SCM)** with modern **Small Language Model (SLM)** architectures in PyTorch.

## Key Engineering Highlights
- **Custom Model Architectures (`models/`)**: Side-by-side comparison of a standard `BaselineTransformer` against `CausalSLM`, featuring **Gated DeltaNet** (`gated_deltanet.py`), **Mixture-of-Recursions / Looped Reasoning** (`delta_mor.py`, `mor_looped.py`, `looped_engine.py`), and inverse/surface renderers.
- **Unified BF16 Training Pipeline (`train.py`, `losses/`)**: Deterministic memmap sharded DataLoader, BF16 mixed-precision autocast, **Liger Kernel** with PyTorch chunked cross-entropy fallback, cosine LR schedule with linear warmup, AdamW, and **JEPA / STP auxiliary losses**.
- **Automated Evaluation & Test Suite (`eval/`, `tests/`)**: Perplexity evaluation, `lm-eval` harness integration, **counterfactual probing** (`counterfactual_probe.py`), parity auditing, and 7 unit test suites covering data, losses, models, and evaluation.
- **Full-Stack Web Inference (`website/`)**: Interactive HTML/CSS/JS frontend backed by Dockerized **Modal** and **Hugging Face Spaces** backends.

## Repository Structure
| Directory | Purpose |
| --- | --- |
| `data/` | Token shard preparation and deterministic memmap dataset loaders |
| `models/` | Baseline Transformer, Causal-SLM, Gated DeltaNet, Delta-MoR, Looped Engine |
| `losses/` | Chunked cross-entropy (Liger Kernel / PyTorch), JEPA loss, STP & auxiliary losses |
| `eval/` | Perplexity, counterfactual probe, and `lm-eval` benchmarking |
| `tests/` | Automated Pytest suites across baseline, causal SLM, chunked CE, MoR, and evals |
| `website/` | Frontend UI + Modal & Hugging Face Spaces deployment bundles |

## Quick Start
```bash
pytest
python train.py --help
python generate.py --help
```
