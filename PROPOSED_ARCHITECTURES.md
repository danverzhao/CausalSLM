# Proposed Next-Generation Architectures (~135M, FLOP-Matched)

This document specifies the two strongest pure-weight ~135M architectures designed to directly satisfy the core project goals (**eliminating causal gaps, premise drift, topology fragmentation, and parametric prior override** on benchmarks like *ContraTable*, *TKFQA*, and *WhatIfBench*, while preserving **verbatim recall** on `BoolQ`/`LAMBADA` and strong perplexity on **70% FineWeb-Edu + 15% FineMath + 15% Stack-Edu** on a single 16 GB GPU).

- **Architecture 1 (Best Pure-Attention Design):** **Input-Anchored Adaptive Looped Transformer (`MoR-Looped`)** — fixes the three structural bottlenecks in current Model B while keeping pure Attention + SwiGLU blocks.
- **Architecture 2 (Best Cross-Paradigm Design):** **Hybrid Gated-DeltaNet + Attention Looped Model with JEPA-Style Latent Aux (`Delta-MoR`)** — adds fast-weight erase-and-write working memory for counterfactual state overrides and an EMA latent predictive objective.

---

## 1. Diagnosis of Structural Bottlenecks in Current Model B (`CausalSLM`)

Before comparing the new designs, three concrete architectural bottlenecks in the current codebase limit performance on the target benchmarks:

1. **No Forward Input Anchor Across Loops (Premise Drift Risk):**
   - In `models/looped_engine.py` (`forward`), `z_0` is only fed into loop 0 (the straight-through bridge `z_h.detach() + (z_0 - z_0.detach())` evaluates to `0` in the forward pass). Across loops `k = 1..4`, FFN layers repeatedly inject memorized parametric priors without re-anchoring to the unmodified prompt context.
2. **Causally Blinded Prepended Latent Slots:**
   - In `models/looped_engine.py`, `latent_slots` are prepended at positions `0..15` (`z_0 = cat([slots, z_causal], dim=1)`) under standard causal attention (`is_causal=True`). Because causal attention only looks left, positions `0..15` can **never attend to `z_causal`**. They act as input-independent attention sinks rather than mutable working registers holding prompt variables.
3. **1-Span Causal Right-Shift Lag & Multi-Loss STE Friction:**
   - In `models/surface_renderer.py`, DLCM right-shifts pooled concepts by 1 so token `t` in span `k` only receives completed concept `k - 1`. For mid-span tokens (critical in math, code, and counterfactual entity swaps), the looped core is blind to the most recent 1–3 tokens, forcing prediction onto the shallow 4-layer Prelude + Verbatim Skip + 4-layer Coda.
   - Balancing 5 losses (`L_NTP`, `L_STP`, `L_comp`, `L_halt`, `L_ortho`) with discrete Straight-Through Estimators (STE) increases optimization variance on 1B–10B token runs.

---

## 2. Architecture 1: Input-Anchored Adaptive Looped Transformer (`MoR-Looped`)

**Core Idea:** Replace horizontal DLCM token compression + prepended slots with **vertical token-level adaptive depth (Mixture-of-Recursions / MoR)** and **per-loop Input-Anchor re-injection**. Every token remains at full resolution (zero causal lag, lossless verbatim recall), while adaptive routing achieves the same ~3x compute savings in deep loops by letting easy tokens exit early and zooming in (`2..4` loops) only on high-surprise tokens.

### Architecture Diagram

```mermaid
flowchart TD
    inX["Input Token IDs (B, T=2048)"] --> emb["Tied Token Embeddings (49152 -> 576)"]
    emb --> pre["Prelude: 4x TransformerBlock (d=576, 9Q/3KV, FFN=1536) + RMSNorm"]
    pre --> projIn["in_proj (576 -> 768) -> Immutable Anchor X_0 (B, T, 768)"]

    projIn --> router0["Depth / Surprise Router (per token)"]
    router0 -->|"~35% trivial tokens: 0 core loops (fast path)"| projOut["out_proj (768 -> 576) + Residual from Prelude"]
    router0 -->|"~65% tokens enter Looped Core (1..4 loops)"| anchorFuse

    subgraph core ["Shared Input-Anchored Looped Core (12 layers: 6L + 6H, d=768, 12Q/4KV, FFN=2048)"]
        direction TD
        anchorFuse["Anchor Injection: H_in = RMSNorm(H + sigmoid(W_a [H, X_0]) * X_0)"]
        lmod["Fast Micro L-Module (6 layers) + Zero-Init Gate"]
        hmod["Slow Macro H-Module (6 layers) + Zero-Init Gate"]
        anchorFuse --> lmod --> hmod
    end

    projIn -.->|"X_0 re-injected at EVERY loop (prevents premise drift)"| anchorFuse
    hmod --> routerK["Per-Token Continue / Halt Router (inspects H^(k), rel_delta)"]
    routerK -->|"Hard tokens (~25% -> 10% -> 5%): next loop (up to K_max=4)"| anchorFuse
    routerK -->|"Exited tokens: freeze state & reuse KV cache"| projOut

    projOut --> coda["Coda: 4x TransformerBlock (d=576, 9Q/3KV, FFN=1536) + Final RMSNorm"]
    coda --> lm["Tied LM Head (576 -> 49152) -> Chunked CE (L_NTP)"]
    hmod -.->|"optional light weight"| lstp["Loop & Token L_STP + Router Budget Loss"]
```

### Component Specifications (~134.5M Unique Params, ~1.0x FLOP-Matched)

| Module | Specs | Unique Params |
| :--- | :--- | ---: |
| **Embeddings (Tied)** | `vocab_size = 49,152`, `d_model = 576` | 28.31M |
| **Prelude** | 4x Llama `TransformerBlock` (`d=576`, 9Q/3KV, `hd=64`, SwiGLU `1536`, RoPE `1e5`) | 14.16M |
| **Core Projections & Gates** | `in_proj` (`576->768`), `out_proj` (`768->576`), `anchor_gate`, `gate_l`, `gate_h`, `depth_router` | ~2.60M |
| **Shared Looped Core** | 12x `TransformerBlock` (6 Micro L + 6 Macro H, `d_core=768`, 12Q/4KV, `hd=64`, SwiGLU `2048`) | 75.52M |
| **Coda** | 4x Llama `TransformerBlock` (`d=576`, 9Q/3KV, `hd=64`, SwiGLU `1536`) + Final `RMSNorm` | 14.16M |
| **Total Unique Parameters** | Matches SmolLM2-135M (`134.52M`) within <0.2% | **~134.75M** |

### Key Mechanisms & Equations

1. **Per-Loop Input-Anchor Re-Injection (Fixes Premise Drift & Parametric Prior Override):**
   - Preserve `X_0 = in_proj(h_prelude)` as an immutable anchor.
   - At the start of **every** outer loop $k \in \{1, \dots, K_{\max}\}$:
     $$\alpha_k = \sigma\big(W_a \cdot \text{RMSNorm}([Z_H^{(k-1)},\; X_0]) + b_a\big)$$
     $$\tilde{Z}_H^{(k-1)} = Z_H^{(k-1)} + \alpha_k \odot X_0$$
   - This guarantees the unmodified counterfactual premise remains directly accessible at loops 2, 3, and 4 instead of eroding under repeated FFN passes.

2. **Token-Level Adaptive Depth Routing (`MoR`, `0..4` Loops):**
   - **FLOP Parity Math:** Baseline spends `30 x 3.54M = 106.2M` active non-embed param-FLOPs/token. Prelude + Coda spend `8 x 3.54M = 28.3M`. Leaving `~78M` active budget for the Core (`75.5M`/pass), an average of **`~1.05` core passes per token** gives **~1.00x exact FLOP parity** with Baseline:
     - ~35% easy/boilerplate tokens take **0 core loops** (Prelude -> Coda = 8 layers)
     - ~40% standard tokens take **1 core loop** (20 effective layers)
     - ~15% harder tokens take **2 core loops** (32 effective layers)
     - ~10% high-surprise / counterfactual / math tokens take **3–4 core loops** (44–56 effective layers)
   - **Strictly Causal Routing & KV Reuse:**
     - **Training (Token-Choice / Expert-Choice-Free for Strict Causality):** Compute per-token router score $r_t^{(k)} = \sigma(w_r^\top \text{RMSNorm}(Z_t^{(k)}) + b_r)$ strictly causally (depends *only* on token $t$). During training, use **soft-gated top-k capacity masking or stochastic depth + straight-through mask** per step, where exited tokens keep their frozen hidden state $Z_t$ and frozen KV entries so deeper tokens can still attend to all earlier tokens without future leakage.
     - **Inference:** Strictly per-position causal early exit. Tokens that exit at depth $k$ freeze their KV cache and are reused as keys/values if a later token continues to depth $k+1$.
     - **VRAM Control (16 GB GPU):** Retain `gradient_checkpointing=True`, `bfloat16`, chunked CE (`ce_chunk_size=512`), and optional `one_step_grad=True` for loops `k >= 3` (with the straight-through anchor bridge into `X_0`).

3. **True Causal Working Memory (No Blinded Prepended Slots):**
   - Drop prepended `latent_slots` entirely.
   - Instead, rely on the **dual per-position `(Z_H, Z_L)` state** across loops (every token carries its own slow macro plan $Z_H$ and fast micro scratchpad $Z_L$ that actively reads all preceding tokens via causal attention).
   - *(Optional add-on if explicit register tokens are desired later)*: Insert periodic **post-chunk register tokens** (e.g., 1 register every 64 tokens *after* the chunk) so causal attention can actually read the preceding segment.

4. **Clean Composite Objective (3 Losses Instead of 5):**
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{NTP}} + \lambda_{\text{budget}} \mathcal{L}_{\text{budget}} + \lambda_{\text{STP}} \mathcal{L}_{\text{STP}}$$
   - $\mathcal{L}_{\text{NTP}}$: Chunked linear cross-entropy.
   - $\mathcal{L}_{\text{budget}}$ (`lambda_budget = 0.01`): Simple squared deviation of mean expected core passes per token from target budget $\bar{k}_{\text{target}} \approx 1.05$ (prevents all-0 collapse and all-4 blowup without H-Net boundary STEs).
   - $\mathcal{L}_{\text{STP}}$ (`lambda_stp = 0.01–0.02`): Geodesic curvature penalty across consecutive loop states (and optionally final token states).

---

## 3. Architecture 2: Hybrid Gated-DeltaNet + Attention Looped Model (`Delta-MoR`)

**Core Idea:** Upgrade Architecture 1's Looped Core from pure Attention to a **Hybrid `Gated DeltaNet` + `Causal GQA Attention` Core (2:1 ratio)** plus a **JEPA-style EMA latent predictive auxiliary loss**.

Why this is theoretically the strongest design across *all* paradigms for your spec:
- **Gated DeltaNet** maintains an explicit matrix working memory $S_t \in \mathbb{R}^{d_k \times d_v}$ updated via an **erase-and-write delta rule** at every token—directly addressing **parametric prior override** (*ContraTable*, *TKFQA*, *WhatIfBench*) by overwriting stale key-value associations in-context.
- **Native Surprise Signal:** The delta-rule prediction error $\Vert S_{t-1} k_t - v_t \Vert$ is a mathematically grounded surprise signal that directly feeds the Adaptive Depth Router ("when incoming context contradicts current working memory, zoom in!").
- **Interleaved Full Causal GQA (1 of every 3 layers)** preserves lossless arbitrary token copying and exact verbatim recall (`BoolQ`, `LAMBADA`, code).
- **JEPA-Style EMA Latent Loss** (zero inference cost) shapes abstract, phrasing-invariant causal state transitions in the core without blurring token-level generation.

### Architecture Diagram

```mermaid
flowchart TD
    inX["Input Token IDs (B, T=2048)"] --> emb["Tied Token Embeddings (49152 -> 576)"]
    emb --> pre["Prelude: 4x Hybrid/GQA Token Layers (d=576) -> X_0 (B, T, 768)"]

    pre --> router0["Depth Router (features: state + DeltaNet surprise ||S*k - v||)"]
    router0 -->|"Easy ~35%: 0 core loops"| projOut["out_proj (768 -> 576) + Prelude Residual"]
    router0 -->|"Hard ~65%: 1..4 loops"| anchor

    subgraph core ["Hybrid Input-Anchored Looped Core (12 layers, d=768, 2:1 DeltaNet:GQA)"]
        direction TD
        anchor["Anchor Injection: H <- H + sigmoid(W_a [H, X_0]) * X_0"]
        blk1["2x Gated DeltaNet Block (Erase-and-Write Matrix Memory S_t + SwiGLU)"]
        blk2["1x Causal GQA Block (12Q/4KV Lossless Lookup + SwiGLU)"]
        rep["Repeated 4x (8 DeltaNet + 4 GQA layers total) + Zero-Init Loop Gate"]
        anchor --> blk1 --> blk2 --> rep
    end

    pre -.->|"X_0 anchored every loop"| anchor
    rep --> routerK["Surprise / Halt Router (uses DeltaNet error + rel_delta)"]
    routerK -->|"High surprise: next loop (up to K_max=4)"| anchor
    routerK -->|"Halted"| projOut

    rep -.->|"Predictor P(Z_t) -> stopgrad EMA(Z_{t+delta})"| jepa["JEPA-Style EMA Latent Loss (L_JEPA, train only)"]
    projOut --> coda["Coda: 4x Token GQA Layers (d=576) + Final RMSNorm"]
    coda --> lm["Tied LM Head (576 -> 49152) -> Chunked CE (L_NTP)"]
```

### Core Mechanism Details

1. **Gated DeltaNet Layer (Replaces Attention in 8 of 12 Core Layers):**
   - For each head ($H = 12$, $d_k = d_v = 64$), compute short causal depthwise Conv1D (`kernel_size = 4`) + L2-normalized keys/queries $(q_t, k_t)$, values $v_t$, decay gate $\alpha_t \in (0, 1)$, and write strength $\beta_t \in (0, 1)$.
   - **Recurrent State Update (Exact Erase-and-Write Delta Rule):**
     $$e_t = S_{t-1} k_t - v_t \quad \text{(in-context prediction error / surprise)}$$
     $$S_t = \alpha_t S_{t-1} - \beta_t e_t k_t^\top = S_{t-1}\big(\alpha_t I - \beta_t k_t k_t^\top\big) + \beta_t v_t k_t^\top$$
     $$o_t = S_t^\top q_t$$
   - **Why it beats standard attention/SSM on counterfactuals:** If the prompt updates an entity attribute ("Alice moved from Paris to Mars"), $S_{t-1} k_{\text{Alice}}$ retrieves the stale value, $e_t$ detects the contradiction, and $-\beta_t e_t k_t^\top$ actively erases the old binding while writing the new one.
   - **Surprise Feed to Depth Router:** Pass per-token normalized $\Vert e_t \Vert_2$ (averaged across heads/DeltaNet layers) directly as an extra input feature to the `DepthRouter` alongside `rel_delta`.
   - **Chunkwise Parallel Training (Fast on Windows without Triton):**
     - Implement the standard **WY-representation chunkwise parallel algorithm** (`chunk_size = 64`) in pure PyTorch BF16/FP32 (`torch.linalg` / matmul-only, zero Triton dependency required on native Windows; optional `flash-linear-attention` kernel on Linux/WSL2).
     - Complexity is $O(T \cdot d_k^2)$ linear in sequence length with full GPU tensor-core utilization.

2. **Hybrid 2:1 Interleaving Pattern Inside the 12-Layer Core:**
   - Pattern: `[DeltaNet, DeltaNet, GQA] x 4` = **8 Gated DeltaNet + 4 Causal GQA** layers.
   - Keep **Prelude (4L)** and **Coda (4L)** as pure Causal GQA (`d = 576`) so token-level local syntax and final verbatim decoding stay sharp and fast.
   - Parameter parity: Each `d=768` DeltaNet block uses slightly more projection params than 12Q/4KV GQA (~`+0.35M`/layer for `q/k/v/o` + `alpha/beta` + `conv1d`). Reduce Core FFN width slightly from `2048` to `1920` (`-0.29M`/layer) to keep total unique parameters right at **~135.0M**.

3. **JEPA-Style EMA Latent Predictive Auxiliary Loss (`L_JEPA`, Zero Inference Cost):**
   - Maintain a lightweight stop-gradient **EMA copy** ($\bar{\theta} \leftarrow 0.996\,\bar{\theta} + 0.004\,\theta$) of the Core output projection (or Prelude->Core encoder).
   - A small 2-layer MLP predictor $P_\phi(Z_t)$ predicts future latent core states $\text{stopgrad}(\bar{Z}_{t+\Delta})$ at horizon $\Delta \in \{1, 4\}$:
     $$\mathcal{L}_{\text{JEPA}} = \frac{1}{|\mathcal{H}|} \sum_{\Delta \in \{1, 4\}} \Big(1 - \cos\big(P_\phi(Z_t),\; \text{stopgrad}(\bar{Z}_{t+\Delta})\big)\Big)$$
   - Combined objective:
     $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{NTP}} + \lambda_{\text{budget}} \mathcal{L}_{\text{budget}} + \lambda_{\text{JEPA}} \mathcal{L}_{\text{JEPA}} + \lambda_{\text{STP}} \mathcal{L}_{\text{STP}}$$
     Recommended starting weights: `lambda_budget = 0.01`, `lambda_jepa = 0.02`, `lambda_stp = 0.01`.
   - At inference, both the EMA encoder and predictor $P_\phi$ are completely discarded (**zero runtime overhead**).

---

## 4. Head-to-Head Comparison Across All Project Criteria

| Criterion | Model A (30L Dense) | Current Model B (DLCM Causal-SLM) | **Arch 1: `MoR-Looped`** | **Arch 2: `Delta-MoR`** |
| :--- | :---: | :---: | :---: | :---: |
| **Causal gaps / multi-hop depth scaling (`k=1..4`)** | Weak (fixed depth) | Strong (when halting works) | **Very Strong** (zero span-lag) | **Very Strong** (zero span-lag) |
| **Premise drift resistance** | Medium | Weak-Medium (no fwd anchor) | **Strong** (`X_0` anchored every loop) | **Very Strong** (`X_0` anchor + Delta state) |
| **Parametric prior override (*ContraTable*/*TKFQA*)** | Weak | Medium | **Strong** | **Best** (explicit erase-and-write $S_t$) |
| **Verbatim recall (`BoolQ`, `LAMBADA`)** | Strong | At risk (relies on skip patch) | **Strong** (full token resolution) | **Strong** (full GQA + token resolution) |
| **FineMath (15%) & Stack-Edu (15%)** | Strong | Penalized by 1-span right-shift | **Strong** | **Very Strong** |
| **Optimization stability (1B–10B tokens)** | Best (1 loss) | Fragile (5 losses + STE) | **High** (3 smooth losses, no STE chunking) | **Medium-High** (chunkwise DeltaNet needs careful FP32 state norm) |
| **Windows 16 GB GPU throughput** | Fastest (~1.0x) | Medium (~0.6–0.8x) | **Fast (~0.85–0.95x)** | **Medium (~0.7–0.85x in pure PyTorch)** |

---

## 5. Recommended Implementation Roadmap for the Other Session

Both architectures reuse `models/components.py`, `losses/chunked_ce.py`, `losses/stp_loss.py`, `train.py`, and `eval/` directly:

1. **Step 1 — Build & Benchmark `MoR-Looped` (Architecture 1) First:**
   - Lowest implementation risk, 100% standard PyTorch SDPA (fast on native Windows), directly isolates the win from fixing the 3 bottlenecks in current Model B.
   - Add `models/mor_looped.py` and `configs/mor_looped_135m.yaml`.
   - Run `scripts/parity_audit.py` to confirm `~135M` unique params and `~1.0x` FLOPs at `target_avg_loops = 1.05`.
   - Sanity-check on 1B tokens against Model A and current Model B; verify:
     - `avg_loops` stays near `1.05` (no collapse to `0` or `4`)
     - Higher `avg_loops` on `FineMath` / `counterfactual_probe.py` than on simple `FineWeb-Edu` spans
     - Monotonic improvement under `force_loops = 1, 2, 3, 4`
2. **Step 2 — Upgrade Core to `Delta-MoR` (Architecture 2):**
   - Add a pure-PyTorch chunkwise `GatedDeltaNet` block (`models/gated_deltanet.py`, chunk size 64, FP32 state accumulation inside chunk scan for BF16 stability) and swap 8 of the 12 Core layers (`2:1` DeltaNet:GQA).
   - Wire normalized DeltaNet prediction error $\Vert S_{t-1} k_t - v_t \Vert$ into the `DepthRouter`.
   - Add optional `--use_jepa_aux` EMA latent predictor (`losses/jepa_loss.py`) as a clean ablation toggle.
   - Compare `Delta-MoR` vs `MoR-Looped` specifically on `eval/counterfactual_probe.py`, `FineMath`, `Stack-Edu`, `BoolQ`, and `LAMBADA`.
