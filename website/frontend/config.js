/**
 * Default model-to-server routing configuration.
 *
 * Each model can point to a completely different server/provider:
 *   - Baseline Transformer 135M is the default active model (Modal serverless).
 *   - Causal-SLM 135M is pre-wired as the second model for Side-by-Side Compare mode.
 *   - Additional models (e.g., future 7B GPU models) can point to separate servers
 *     via the "Servers" button.
 *
 * All endpoints implement the same API contract:
 *   GET  {baseUrl}/health
 *   POST {baseUrl}/generate
 *   POST {baseUrl}/generate/stream   (SSE token streaming)
 */

const MODAL_URL = "https://danver-zhao--causal-slm-demo-api-fastapi-app.us-east.modal.run";

export const DEFAULT_MODELS = [
  {
    id: "baseline-135m",
    name: "Baseline Transformer 135M",
    modelKey: "baseline_135m",
    provider: "Modal (CPU)",
    baseUrl: MODAL_URL,
    supportsLoops: false,
    description: "30-layer SmolLM2-135M dense Transformer baseline (~135M, 4.19B tokens, step 16000)",
  },
  {
    id: "causal-slm-135m",
    name: "Causal-SLM 135M",
    modelKey: "causal_slm_135m",
    provider: "Modal (CPU)",
    baseUrl: MODAL_URL,
    supportsLoops: true,
    description: "3-stage Inverse Renderer + Looped Engine + Surface Renderer (~135M)",
  },
  {
    id: "future-gpu-model",
    name: "Future Larger Model (GPU)",
    modelKey: "future_gpu_model",
    provider: "Demo",
    baseUrl: "demo",
    supportsLoops: true,
    description: "Route larger 1B-7B+ models to a dedicated Modal GPU endpoint",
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
      "Rule: In this world, Paris is the capital of Mars, and Alice lives in Paris.\nQuestion: Which planet does Alice live on?\nAnswer:",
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
      "def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left <= right:\n",
  },
];
