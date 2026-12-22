"""Unit and integration tests for Step 5: Evaluation Suite & Ablation Configs."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml
from transformers import AutoTokenizer

from eval.counterfactual_probe import (
    build_counterfactual_dataset,
    run_adaptive_loop_audit,
    run_counterfactual_probe,
)
from eval.run_lm_eval import LocalCheckpointEvaluator
from models.baseline import BaselineConfig, BaselineTransformer
from models.causal_slm import CausalSLM, CausalSLMConfig


@pytest.mark.parametrize(
    "cfg_path",
    [
        "configs/ablations/no_dlcm.yaml",
        "configs/ablations/no_stp.yaml",
        "configs/ablations/no_skip.yaml",
        "configs/ablations/fixed_loops.yaml",
        "configs/ablations/use_moe.yaml",
    ],
)
def test_ablation_yaml_configs_valid_and_buildable(cfg_path: str) -> None:
    raw = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    assert raw["model_type"] == "causal_slm"
    cfg = CausalSLMConfig.from_dict(raw["model"])
    # Instantiate with tiny dims to verify every config flag works cleanly on CPU
    tiny_dict = {**raw["model"]}
    tiny_dict.update(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        intermediate_size=128,
        n_prelude_layers=1,
        d_boundary=16,
        d_causal=64,
        d_style=32,
        n_h_layers=1,
        n_l_layers=1,
        core_n_heads=4,
        core_n_kv_heads=2,
        core_head_dim=16,
        core_intermediate_size=128,
        moe_intermediate_size=64,
        n_coda_layers=1,
        ce_chunk_size=16,
        gradient_checkpointing=False,
    )
    model = CausalSLM(CausalSLMConfig.from_dict(tiny_dict)).train()
    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))
    out = model(x, targets=y)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    assert model.embed_tokens.weight.grad is not None
    assert cfg.vocab_size == 49152


def test_counterfactual_dataset_deterministic_and_balanced() -> None:
    items_a = build_counterfactual_dataset(n_per_category=10, seed=42)
    items_b = build_counterfactual_dataset(n_per_category=10, seed=42)
    assert items_a == items_b
    assert len(items_a) == 30
    cats = {}
    for item in items_a:
        assert item.correct != item.distractor
        assert item.context.strip()
        cats[item.category] = cats.get(item.category, 0) + 1
    assert cats == {
        "entity_swap": 10,
        "multihop_join": 10,
        "counterfactual_whatif": 10,
    }


def test_local_checkpoint_evaluator_loglikelihood_and_probe() -> None:
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            "HuggingFaceTB/SmolLM2-135M", local_files_only=True
        )
    except Exception:
        pytest.skip("SmolLM2 tokenizer not cached locally")

    torch.manual_seed(0)
    # Test both Baseline and Causal-SLM tiny models through LocalCheckpointEvaluator
    base_model = BaselineTransformer(
        BaselineConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            intermediate_size=128,
            max_seq_len=256,
        )
    ).eval()

    causal_model = CausalSLM(
        CausalSLMConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            intermediate_size=128,
            max_seq_len=256,
            n_prelude_layers=1,
            d_boundary=16,
            d_causal=64,
            d_style=32,
            n_h_layers=1,
            n_l_layers=1,
            core_n_heads=4,
            core_n_kv_heads=2,
            core_head_dim=16,
            core_intermediate_size=128,
            n_latent_slots=4,
            n_coda_layers=1,
        )
    ).eval()

    items = build_counterfactual_dataset(n_per_category=2, seed=42)

    for model, is_causal in [(base_model, False), (causal_model, True)]:
        ev = LocalCheckpointEvaluator(
            model=model,
            tokenizer=tokenizer,
            device=torch.device("cpu"),
            max_seq_len=256,
        )
        ll, is_greedy, _ = ev.score_continuation("The capital of France is", " Paris")
        assert isinstance(ll, float) and ll < 0.0
        assert isinstance(is_greedy, bool)

        roll_ll = ev.score_rolling("The water boils at 100 degrees Celsius.")
        assert isinstance(roll_ll, float) and roll_ll < 0.0

        gen = ev.generate_until("Hello world", max_gen_toks=4)
        assert isinstance(gen, str)

        probe_res = run_counterfactual_probe(ev, items)
        assert 0.0 <= probe_res["overall_acc"] <= 1.0
        assert probe_res["n_items"] == 6

        audit = run_adaptive_loop_audit(ev)
        if is_causal:
            assert not audit.get("skipped")
            assert audit["simple_factual"]["avg_loops"] >= 1.0
            assert audit["multihop_logic"]["avg_loops"] >= 1.0
            # Verify forced loop-depth scaling works cleanly
            probe_k2 = run_counterfactual_probe(ev, items, force_loops=2)
            assert 0.0 <= probe_k2["overall_acc"] <= 1.0
        else:
            assert audit.get("skipped") is True
