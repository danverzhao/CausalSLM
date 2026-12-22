/**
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
