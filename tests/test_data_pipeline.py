"""Unit and integration tests for Step 1: Shared Data Pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from data.dataset import (
    DeterministicSequenceSampler,
    MemmapTokenDataset,
    create_dataloader,
    load_manifest,
)


def _write_fake_shards(
    root: Path,
    shard_lengths: list[int],
    split: str = "train",
    vocab_size: int = 49152,
) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    shards_meta = []
    total_tokens = 0
    for i, length in enumerate(shard_lengths):
        fname = f"{split}_{i:05d}.bin"
        arr = rng.integers(0, vocab_size, size=length, dtype=np.uint16)
        fpath = root / fname
        arr.astype("<u2").tofile(fpath)
        sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        shards_meta.append(
            {"filename": fname, "num_tokens": int(length), "sha256": sha}
        )
        total_tokens += int(length)

    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "tokenizer": "HuggingFaceTB/SmolLM2-135M",
            "vocab_size": vocab_size,
            "eos_token_id": 0,
            "dtype": "uint16",
            "seed": 42,
            "splits": {},
        }
    manifest["splits"][split] = {
        "total_tokens": total_tokens,
        "shards": shards_meta,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def test_memmap_dataset_exact_packing_and_multishard(tmp_path: Path) -> None:
    # Two shards: 5000 tokens and 4200 tokens with seq_len=2048
    # Shard 0 -> (5000 - 1) // 2048 = 2 sequences
    # Shard 1 -> (4200 - 1) // 2048 = 2 sequences
    _write_fake_shards(tmp_path, [5000, 4200], split="train")
    ds = MemmapTokenDataset.from_manifest(tmp_path, split="train", seq_len=2048)
    try:
        assert len(ds) == 4
        assert ds.total_raw_tokens == 9200
        assert ds.usable_tokens == 4 * 2048

        x0, y0 = ds[0]
        x1, y1 = ds[1]
        x2, y2 = ds[2]

        assert x0.shape == (2048,) and y0.shape == (2048,)
        assert x0.dtype == torch.long and y0.dtype == torch.long
        # Causal shift property within every sequence
        assert torch.equal(y0[:-1], x0[1:])
        assert torch.equal(y1[:-1], x1[1:])
        assert torch.equal(y2[:-1], x2[1:])
        # Contiguous packing across adjacent sequences in the same shard
        assert y0[-1].item() == x1[0].item()
    finally:
        ds.close()


def test_deterministic_dataloader_and_exact_resume(tmp_path: Path) -> None:
    _write_fake_shards(tmp_path, [30000], split="train")

    loader_a, ds_a = create_dataloader(
        tmp_path, split="train", seq_len=512, batch_size=4, seed=42, shuffle=True
    )
    loader_b, ds_b = create_dataloader(
        tmp_path, split="train", seq_len=512, batch_size=4, seed=42, shuffle=True
    )
    try:
        batches_a = list(loader_a)
        batches_b = list(loader_b)
        assert len(batches_a) == len(batches_b) > 0
        for (xa, ya), (xb, yb) in zip(batches_a, batches_b):
            assert torch.equal(xa, xb)
            assert torch.equal(ya, yb)

        # Resume after 3 batches (12 sequences)
        loader_resumed, ds_r = create_dataloader(
            tmp_path,
            split="train",
            seq_len=512,
            batch_size=4,
            seed=42,
            shuffle=True,
            start_sequence=12,
        )
        try:
            batches_r = list(loader_resumed)
            assert len(batches_r) == len(batches_a) - 3
            for (xr, yr), (xa, ya) in zip(batches_r, batches_a[3:]):
                assert torch.equal(xr, xa)
                assert torch.equal(yr, ya)
        finally:
            ds_r.close()
    finally:
        ds_a.close()
        ds_b.close()


def test_sampler_epoch_changes_order() -> None:
    s0 = list(DeterministicSequenceSampler(100, seed=7, shuffle=True, epoch=0))
    s1 = list(DeterministicSequenceSampler(100, seed=7, shuffle=True, epoch=1))
    assert sorted(s0) == list(range(100))
    assert sorted(s1) == list(range(100))
    assert s0 != s1


def test_dev_shard_integration() -> None:
    """Validate the prepared dev shard on disk if present."""
    dev_dir = Path("data/shards_dev")
    if not (dev_dir / "manifest.json").exists():
        pytest.skip("data/shards_dev not prepared yet")

    manifest = load_manifest(dev_dir)
    assert manifest["tokenizer"] == "HuggingFaceTB/SmolLM2-135M"
    assert manifest["vocab_size"] == 49152
    assert manifest["dtype"] == "uint16"
    assert "train" in manifest["splits"]
    assert "val" in manifest["splits"]

    if not manifest.get("synthetic", False):
        train_sources = manifest["splits"]["train"].get("source_token_counts", {})
        train_total = manifest["splits"]["train"]["total_tokens"]
        assert len(train_sources) == 3
        expected_weights = {s["name"]: s["weight"] for s in manifest["sources"]}
        for src_name, tok_count in train_sources.items():
            assert tok_count > 0, f"Source {src_name} contributed 0 tokens"
            frac = tok_count / train_total
            assert abs(frac - expected_weights[src_name]) < 0.01, (
                f"Source {src_name} token fraction {frac:.4f} drifted from "
                f"target {expected_weights[src_name]:.4f}"
            )

    loader_1, ds_1 = create_dataloader(
        dev_dir, split="train", seq_len=2048, batch_size=4, seed=42, shuffle=True
    )
    loader_2, ds_2 = create_dataloader(
        dev_dir, split="train", seq_len=2048, batch_size=4, seed=42, shuffle=True
    )
    try:
        assert len(ds_1) > 0
        x1, y1 = next(iter(loader_1))
        x2, y2 = next(iter(loader_2))
        assert x1.shape == (4, 2048)
        assert y1.shape == (4, 2048)
        assert torch.equal(x1, x2) and torch.equal(y1, y2)
        assert int(x1.min().item()) >= 0
        assert int(x1.max().item()) < 49152
        assert torch.equal(y1[:, :-1], x1[:, 1:])
    finally:
        ds_1.close()
        ds_2.close()

    val_loader, val_ds = create_dataloader(
        dev_dir, split="val", seq_len=2048, batch_size=4, seed=42, shuffle=False
    )
    try:
        assert len(val_ds) > 0
        xv, yv = next(iter(val_loader))
        assert xv.shape == (4, 2048)
        assert torch.equal(yv[:, :-1], xv[:, 1:])
    finally:
        val_ds.close()
