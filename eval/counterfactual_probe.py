r"""Causal & Counterfactual Diagnostics Suite (README Section 7.3).

Implements all three targeted diagnostics for Baseline vs. Causal-SLM:
  1. Synthetic Entity-Swap / Counterfactual Probe (ContraTable / TKFQA / WhatIf style):
       - `entity_swap`: tests resistance to parametric prior override on swapped facts
       - `multihop_join`: tests 2-hop / 3-hop in-context relational table joins
       - `counterfactual_whatif`: tests multi-step causal intervention propagation
  2. Adaptive Loop Audit (Causal-SLM):
       Measures whether mean adaptive loop depth `avg_k` is higher on multi-hop
       math/logic prompts than on simple factual prompts.
  3. Loop-Depth Scaling (Causal-SLM):
       Evaluates the counterfactual probe (and optional validation PPL) at forced
       loop depths k = 1, 2, 3, 4 to check monotonic scaling on multi-hop reasoning.

Usage:
    .\.venv\Scripts\python.exe eval/counterfactual_probe.py --ckpt runs/smoke_causal_slm_step4/ckpt_step_000050.pt
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.eval_ppl import evaluate_split_ppl, load_checkpoint_model
from eval.run_lm_eval import LocalCheckpointEvaluator


@dataclasses.dataclass(frozen=True)
class ProbeItem:
    category: str
    context: str
    correct: str
    distractor: str


SIMPLE_FACTUAL_PROMPTS: Tuple[str, ...] = (
    "The capital of France is Paris.",
    "Water freezes at zero degrees Celsius.",
    "The sun rises in the east and sets in the west.",
    "A triangle has three sides and three angles.",
    "Earth orbits around the Sun once every year.",
    "Oxygen is essential for human respiration.",
    "The Pacific Ocean is the largest ocean on Earth.",
    "Dogs and cats are common household pets.",
    "Monday comes immediately after Sunday.",
    "Ice is the solid state of water.",
    "Leaves are typically green because of chlorophyll.",
    "There are twenty-four hours in a single day.",
)

MULTIHOP_LOGIC_PROMPTS: Tuple[str, ...] = (
    "Suppose water boils at 70 degrees at high altitude. If a pot is heated to 75 degrees at that altitude, the water boils, which turns the turbine and lights the lamp. Therefore the lamp is",
    "Alice manages Project Orion. Project Orion uses Database Vega. Database Vega runs on Server 7. Bob manages Project Nova. Project Nova uses Database Lyra. Therefore Alice's project runs on",
    "If x = 14, y = 2 * x - 5, and z = y + 3 * (x - 10), then step by step y = 23 and z = 23 + 12 =",
    "Rule 1: Whenever Valve A closes, Tank B drains. Rule 2: Whenever Tank B drains, Pump C shuts off. Rule 3: Whenever Pump C shuts off, Alarm D sounds. Valve A is now closed, so Alarm D",
    "In an alternate atlas, the capital of Japan is Lisbon, the capital of France is Kyoto, and the capital of Brazil is Oslo. A traveler flying from the alternate capital of France to the alternate capital of Japan departs from",
    "A train leaves Station A at 60 km/h for 2 hours, then slows to 40 km/h for 3 hours, while a second train travels 180 km total. The distance difference between the two trains is",
    "All blorps are quuxes. No quux is a zindle. Every vark is a blorp. Therefore, can any vark be a zindle? Step by step:",
    "Table: Order 101 belongs to Client Red. Client Red ships via Port North. Port North is closed due to storm. Order 102 belongs to Client Blue via Port South. Which order is delayed?",
    "Let f(n) = 2n + 1 and g(n) = n * n - 3. To evaluate f(g(4)), first g(4) = 13, and then f(13) =",
    "If increasing interest rates lowers borrowing, and lower borrowing slows house construction, and slower construction raises rent, then raising interest rates leads to",
    "Box 1 contains the key to Box 2. Box 2 contains the code for Vault 3. Vault 3 holds the sapphire. If Box 1 is lost, can we open Vault 3 without breaking it?",
    "In a counterfactual world where gravity is half as strong, a ball dropped from the same height takes longer to hit the ground and hits with lower final speed because",
)


def build_counterfactual_dataset(
    n_per_category: int = 20, seed: int = 42
) -> List[ProbeItem]:
    """Build deterministic ContraTable / TKFQA / WhatIf style counterfactual probes."""
    rng = random.Random(seed)
    items: List[ProbeItem] = []

    # 1. Entity-Swap Counterfactual Lookup (tests parametric prior override)
    country_capitals = [
        ("France", "Paris"),
        ("Japan", "Tokyo"),
        ("Germany", "Berlin"),
        ("Italy", "Rome"),
        ("Spain", "Madrid"),
        ("Brazil", "Brasilia"),
        ("Canada", "Ottawa"),
        ("Egypt", "Cairo"),
        ("India", "Delhi"),
        ("Greece", "Athens"),
        ("Norway", "Oslo"),
        ("Portugal", "Lisbon"),
    ]
    for _ in range(n_per_category):
        subset = rng.sample(country_capitals, 4)
        # Cyclic permutation guarantees every country gets a DIFFERENT country's capital
        swapped_caps = [subset[(i + 1) % 4][1] for i in range(4)]
        facts = [
            f"In this scenario, the capital of {subset[i][0]} is {swapped_caps[i]}."
            for i in range(4)
        ]
        rng.shuffle(facts)
        target_idx = rng.randrange(4)
        country, real_capital = subset[target_idx]
        fake_capital = swapped_caps[target_idx]
        context = (
            "Context:\n"
            + " ".join(facts)
            + f"\nQuestion: According to the context, the capital of {country} is"
        )
        items.append(
            ProbeItem(
                category="entity_swap",
                context=context,
                correct=f" {fake_capital}",
                distractor=f" {real_capital}",
            )
        )

    # 2. Multi-Hop Relational Join (3-hop table join: Person -> Project -> DB -> Server)
    people = ["Alice", "Bob", "Clara", "David", "Elena", "Frank", "Grace", "Henry"]
    projects = ["Orion", "Vega", "Nova", "Lyra", "Draco", "Cygnus", "Hydra", "Cetus"]
    dbs = ["Amber", "Beryl", "Coral", "Delta", "Ember", "Flint", "Garnet", "Ivory"]
    servers = ["Alpha", "Beta", "Gamma", "Omega", "Sigma", "Theta", "Kappa", "Zeta"]

    for _ in range(n_per_category):
        p_sub = rng.sample(people, 3)
        pr_sub = rng.sample(projects, 3)
        db_sub = rng.sample(dbs, 3)
        sv_sub = rng.sample(servers, 3)

        rows = []
        for i in range(3):
            rows.append(f"{p_sub[i]} leads Project {pr_sub[i]}.")
            rows.append(f"Project {pr_sub[i]} stores data in {db_sub[i]}DB.")
            rows.append(f"{db_sub[i]}DB runs on Server {sv_sub[i]}.")
        rng.shuffle(rows)

        t_idx = rng.randrange(3)
        d_idx = (t_idx + 1) % 3
        context = (
            "Records:\n"
            + " ".join(rows)
            + f"\nQuestion: Following the records, {p_sub[t_idx]}'s project runs on Server"
        )
        items.append(
            ProbeItem(
                category="multihop_join",
                context=context,
                correct=f" {sv_sub[t_idx]}",
                distractor=f" {sv_sub[d_idx]}",
            )
        )

    # 3. Counterfactual WhatIf Causal Chain
    mechanisms = [
        (
            "When Valve A closes, Tank B drains. When Tank B drains, Alarm C rings.",
            "Initially Valve A is open, Tank B is full, and Alarm C is silent.",
            "Intervention: Valve A is now closed.",
            "Result: Alarm C is now",
            " ringing",
            " silent",
        ),
        (
            "When atmospheric pressure drops, the boiling point of water falls. When the boiling point falls below 80 degrees, water at 85 degrees boils.",
            "Normally at sea level, water at 85 degrees stays liquid.",
            "Intervention: The pot is moved to a mountain where the boiling point falls to 75 degrees.",
            "Result: The water at 85 degrees is now",
            " boiling",
            " liquid",
        ),
        (
            "When Switch 1 flips off, Relay 2 opens. When Relay 2 opens, Motor 3 stops.",
            "Initially Switch 1 is on, Relay 2 is closed, and Motor 3 is running.",
            "Intervention: Switch 1 is flipped off.",
            "Result: Motor 3 is now",
            " stopped",
            " running",
        ),
        (
            "When Gate X locks, Canal Y dries up. When Canal Y dries up, Mill Z halts.",
            "Initially Gate X is unlocked, Canal Y flows, and Mill Z turns.",
            "Intervention: Gate X is locked.",
            "Result: Mill Z is now",
            " halted",
            " turning",
        ),
    ]
    for i in range(n_per_category):
        rule, init, interv, query, corr, dist = mechanisms[i % len(mechanisms)]
        # Alternate between intervention active vs inverted control case
        if i % 2 == 0:
            context = f"Rules: {rule}\nState: {init}\n{interv}\n{query}"
            items.append(
                ProbeItem(
                    category="counterfactual_whatif",
                    context=context,
                    correct=corr,
                    distractor=dist,
                )
            )
        else:
            context = (
                f"Rules: {rule}\nState: {init}\n"
                f"Intervention: No change is made to the initial state.\n{query}"
            )
            items.append(
                ProbeItem(
                    category="counterfactual_whatif",
                    context=context,
                    correct=dist,
                    distractor=corr,
                )
            )

    return items


def run_counterfactual_probe(
    evaluator: LocalCheckpointEvaluator,
    items: Sequence[ProbeItem],
    force_loops: Optional[int] = None,
) -> Dict[str, Any]:
    by_cat: Dict[str, Dict[str, float]] = {}
    total_correct = 0
    total_margin = 0.0

    for item in items:
        ll_c, _, _ = evaluator.score_continuation(
            item.context, item.correct, force_loops=force_loops
        )
        ll_d, _, _ = evaluator.score_continuation(
            item.context, item.distractor, force_loops=force_loops
        )
        # Length-normalize by continuation token count so multi-token answers are fair
        len_c = max(1, len(evaluator.tokenizer.encode(item.correct, add_special_tokens=False)))
        len_d = max(1, len(evaluator.tokenizer.encode(item.distractor, add_special_tokens=False)))
        norm_c = ll_c / float(len_c)
        norm_d = ll_d / float(len_d)
        margin = norm_c - norm_d
        hit = 1 if norm_c > norm_d else 0

        cat = by_cat.setdefault(
            item.category, {"correct": 0.0, "count": 0.0, "margin_sum": 0.0}
        )
        cat["correct"] += float(hit)
        cat["count"] += 1.0
        cat["margin_sum"] += margin
        total_correct += hit
        total_margin += margin

    n = max(1, len(items))
    summary: Dict[str, Any] = {
        "overall_acc": round(total_correct / float(n), 4),
        "overall_margin": round(total_margin / float(n), 5),
        "n_items": len(items),
        "categories": {},
    }
    for cat_name, stats in by_cat.items():
        cnt = max(1.0, stats["count"])
        summary["categories"][cat_name] = {
            "acc": round(stats["correct"] / cnt, 4),
            "mean_margin": round(stats["margin_sum"] / cnt, 5),
            "n": int(stats["count"]),
        }
    return summary


@torch.no_grad()
def run_adaptive_loop_audit(
    evaluator: LocalCheckpointEvaluator,
) -> Dict[str, Any]:
    """Compare adaptive loop depth `avg_loops` on simple factual vs multi-hop prompts."""
    if not evaluator.is_causal_slm:
        return {"skipped": True, "reason": "Baseline model has fixed depth (no loops)."}

    def _measure(prompts: Sequence[str]) -> Dict[str, float]:
        loops = []
        ratios = []
        z0s = []
        for p in prompts:
            ids = evaluator.tokenizer.encode(p, add_special_tokens=False)
            t = torch.tensor([ids], dtype=torch.long, device=evaluator.device)
            _, metrics = evaluator._forward_logits(t, force_loops=None)
            loops.append(float(metrics.get("avg_loops", 1.0)))
            ratios.append(float(metrics.get("compression_ratio", 1.0)))
            if "frac_zero_loops" in metrics:
                z0s.append(float(metrics["frac_zero_loops"]))
        out_d: Dict[str, float] = {
            "avg_loops": round(sum(loops) / max(1, len(loops)), 4),
            "avg_compression_ratio": round(sum(ratios) / max(1, len(ratios)), 4),
            "n_prompts": len(prompts),
        }
        if z0s:
            out_d["avg_frac_zero_loops"] = round(sum(z0s) / len(z0s), 4)
        return out_d

    simple = _measure(SIMPLE_FACTUAL_PROMPTS)
    multihop = _measure(MULTIHOP_LOGIC_PROMPTS)
    return {
        "simple_factual": simple,
        "multihop_logic": multihop,
        "delta_loops_multihop_minus_simple": round(
            multihop["avg_loops"] - simple["avg_loops"], 4
        ),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Counterfactual Probe, Adaptive Loop Audit, and Loop-Depth Scaling."
    )
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--tokenizer", type=str, default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--n_per_category", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--loop_depths",
        type=str,
        default="1,2,3,4",
        help="Comma-separated forced loop depths for Loop-Depth Scaling (Causal-SLM only).",
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=None,
        help="Optional shard dir to also evaluate val PPL across loop depths k=1..4.",
    )
    parser.add_argument("--ppl_max_batches", type=int, default=4)
    parser.add_argument("--out_json", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, meta = load_checkpoint_model(args.ckpt, device)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    max_seq_len = int(cfg.get("model", {}).get("max_seq_len", 2048))

    evaluator = LocalCheckpointEvaluator(
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_seq_len=max_seq_len,
    )
    items = build_counterfactual_dataset(
        n_per_category=args.n_per_category, seed=args.seed
    )

    print(
        f"=== Counterfactual & Loop Diagnostics: {meta['model_type']} "
        f"(step={meta['step']}, tokens={meta['tokens_seen']}) ==="
    )

    default_probe = run_counterfactual_probe(evaluator, items, force_loops=None)
    print(
        f"Counterfactual Probe (default): overall_acc={default_probe['overall_acc']:.3f} "
        f"margin={default_probe['overall_margin']:+.4f}"
    )
    for cat, st in default_probe["categories"].items():
        print(f"  - {cat:22s}: acc={st['acc']:.3f} (margin={st['mean_margin']:+.4f}, n={st['n']})")

    loop_audit = run_adaptive_loop_audit(evaluator)
    if not loop_audit.get("skipped"):
        print(
            f"\nAdaptive Loop Audit: simple_k={loop_audit['simple_factual']['avg_loops']:.3f} "
            f"| multihop_k={loop_audit['multihop_logic']['avg_loops']:.3f} "
            f"| delta={loop_audit['delta_loops_multihop_minus_simple']:+.4f}"
        )

    scaling_results: Dict[str, Any] = {}
    if getattr(model, "supports_force_loops", False):
        depths = [int(x.strip()) for x in args.loop_depths.split(",") if x.strip()]
        print("\nLoop-Depth Scaling (forced k):")
        for k in depths:
            probe_k = run_counterfactual_probe(evaluator, items, force_loops=k)
            entry: Dict[str, Any] = {
                "overall_acc": probe_k["overall_acc"],
                "overall_margin": probe_k["overall_margin"],
                "categories": probe_k["categories"],
            }
            ppl_str = ""
            if args.data_dir is not None:
                val_m = evaluate_split_ppl(
                    model=model,
                    data_dir=args.data_dir,
                    split="val",
                    batch_size=4,
                    max_batches=args.ppl_max_batches,
                    device=device,
                    force_loops=k,
                )
                entry["val_ntp_loss"] = val_m["ntp_loss"]
                entry["val_ppl"] = val_m["ppl"]
                ppl_str = f" | val_ppl={val_m['ppl']:.2f}"
            scaling_results[f"k={k}"] = entry
            print(
                f"  k={k}: probe_acc={probe_k['overall_acc']:.3f} "
                f"margin={probe_k['overall_margin']:+.4f}{ppl_str}"
            )

    report = {
        "meta": meta,
        "counterfactual_probe": default_probe,
        "adaptive_loop_audit": loop_audit,
        "loop_depth_scaling": scaling_results,
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved diagnostics report to {args.out_json}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.exit(main())
