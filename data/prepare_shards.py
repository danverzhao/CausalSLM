"""Stream open-source pretraining mixture into deterministic uint16 .bin shards.

Mixture (README Section 3):
  - HuggingFaceFW/fineweb-edu (~70%)
  - HuggingFaceTB/finemath    (~15%)
  - Code / SmolLM corpus      (~15%)

Guarantees:
  - Hard token caps (`--train_tokens`, `--val_tokens`) so unbounded downloads never occur.
  - Strict train/val disjointness: validation documents are drawn from the head of each
    stream before training token collection begins.
  - Exact token-count tracking, per-source accounting, and SHA-256 shard manifests so
    Baseline and Causal-SLM consume bit-identical token streams.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from tqdm import tqdm


DEFAULT_TOKENIZER = "HuggingFaceTB/SmolLM2-135M"


@dataclasses.dataclass(frozen=True)
class SourceSpec:
    name: str
    repo_id: str
    config_name: Optional[str]
    split: str
    text_column: str
    weight: float


DEFAULT_SOURCES: Tuple[SourceSpec, ...] = (
    SourceSpec(
        name="fineweb_edu",
        repo_id="HuggingFaceFW/fineweb-edu",
        config_name="sample-10BT",
        split="train",
        text_column="text",
        weight=0.70,
    ),
    SourceSpec(
        name="finemath",
        repo_id="HuggingFaceTB/finemath",
        config_name="finemath-4plus",
        split="train",
        text_column="text",
        weight=0.15,
    ),
    SourceSpec(
        name="codeparrot_clean",
        repo_id="codeparrot/codeparrot-clean",
        config_name=None,
        split="train",
        text_column="content",
        weight=0.15,
    ),
)


class ShardWriter:
    """Incrementally writes uint16 token arrays into fixed-size `.bin` shards."""

    def __init__(
        self,
        output_dir: Path,
        split_name: str,
        shard_size: int,
        vocab_size: int,
    ) -> None:
        if shard_size <= 0:
            raise ValueError(f"shard_size must be positive, got {shard_size}")
        if vocab_size > 65535:
            raise ValueError(
                f"vocab_size={vocab_size} exceeds uint16 capacity (65535)."
            )
        self.output_dir = output_dir
        self.split_name = split_name
        self.shard_size = int(shard_size)
        self.vocab_size = int(vocab_size)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._buffer: List[int] = []
        self._shard_idx: int = 0
        self._shards_meta: List[Dict[str, Any]] = []
        self._total_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    def add_tokens(self, tokens: Sequence[int]) -> int:
        """Append token IDs, flushing completed shards. Returns tokens added."""
        if not tokens:
            return 0
        self._buffer.extend(tokens)
        self._total_tokens += len(tokens)
        while len(self._buffer) >= self.shard_size:
            chunk = self._buffer[: self.shard_size]
            self._buffer = self._buffer[self.shard_size :]
            self._write_shard(chunk)
        return len(tokens)

    def _write_shard(self, chunk: List[int]) -> None:
        arr = np.asarray(chunk, dtype=np.int64)
        if arr.size == 0:
            return
        min_id = int(arr.min())
        max_id = int(arr.max())
        if min_id < 0 or max_id >= self.vocab_size:
            raise ValueError(
                f"Token IDs out of range [0, {self.vocab_size}): "
                f"min={min_id}, max={max_id}"
            )
        u16 = arr.astype("<u2")
        fname = f"{self.split_name}_{self._shard_idx:05d}.bin"
        fpath = self.output_dir / fname
        u16.tofile(fpath)
        sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        self._shards_meta.append(
            {
                "filename": fname,
                "num_tokens": int(u16.size),
                "sha256": sha,
            }
        )
        self._shard_idx += 1

    def finalize(self) -> Dict[str, Any]:
        """Flush any remaining buffered tokens and return split manifest dict."""
        if self._buffer:
            self._write_shard(self._buffer)
            self._buffer = []
        return {
            "total_tokens": self._total_tokens,
            "shards": self._shards_meta,
        }


def _open_hf_stream(spec: SourceSpec, max_retries: int = 10) -> Iterator[str]:
    """Open a HuggingFace streaming dataset and yield non-empty text documents.

    Automatically resumes past transient HTTP/connection errors using `ds.skip(seen)`
    with exponential backoff so multi-billion-token streaming jobs don't abort.
    """
    from datasets import load_dataset

    col = spec.text_column
    seen_rows = 0
    attempt = 0

    while True:
        try:
            ds = load_dataset(
                spec.repo_id,
                name=spec.config_name,
                split=spec.split,
                streaming=True,
            )
            if seen_rows > 0:
                ds = ds.skip(seen_rows)
            for row in ds:
                seen_rows += 1
                attempt = 0
                text = row.get(col)
                if isinstance(text, str) and text.strip():
                    yield text
            return
        except Exception as exc:
            attempt += 1
            if attempt > max_retries:
                raise
            wait_s = min(60.0, 5.0 * (2 ** (attempt - 1)))
            print(
                f"[prepare_shards] Stream '{spec.name}' error at row {seen_rows:,} "
                f"(attempt {attempt}/{max_retries}): {exc!r} — retrying in {wait_s:.0f}s...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(wait_s)


def _tokenize_doc(tokenizer: Any, text: str, eos_id: int) -> List[int]:
    ids: List[int] = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        return []
    ids.append(eos_id)
    return ids


def _collect_split(
    output_dir: Path,
    split_name: str,
    target_tokens: int,
    shard_size: int,
    sources: Sequence[SourceSpec],
    streams: Dict[str, Iterator[str]],
    tokenizer: Any,
    eos_id: int,
    vocab_size: int,
    rng: np.random.Generator,
) -> Tuple[Dict[str, Any], Dict[str, int], Dict[str, int]]:
    """Stream documents according to mixture weights until target_tokens is reached."""
    writer = ShardWriter(output_dir, split_name, shard_size, vocab_size)
    weights = np.array([s.weight for s in sources], dtype=np.float64)
    weights = weights / weights.sum()
    source_names = [s.name for s in sources]

    token_counts: Dict[str, int] = {name: 0 for name in source_names}
    doc_counts: Dict[str, int] = {name: 0 for name in source_names}
    exhausted: set[str] = set()

    pbar = tqdm(
        total=target_tokens,
        desc=f"Preparing {split_name}",
        unit="tok",
        unit_scale=True,
    )
    try:
        while writer.total_tokens < target_tokens:
            active_indices = [
                i for i, name in enumerate(source_names) if name not in exhausted
            ]
            if not active_indices:
                raise RuntimeError(
                    f"All data streams exhausted at {writer.total_tokens:,} / "
                    f"{target_tokens:,} tokens for split '{split_name}'."
                )
            active_weights = weights[active_indices]
            active_weights = active_weights / active_weights.sum()
            # Token-deficit-weighted sampling keeps documents randomly interleaved
            # while matching target *token* proportions despite differing doc lengths.
            projected_total = float(writer.total_tokens) + 2048.0
            deficits = np.array(
                [
                    max(
                        0.0,
                        projected_total * float(active_weights[j])
                        - float(token_counts[source_names[idx]]),
                    )
                    for j, idx in enumerate(active_indices)
                ],
                dtype=np.float64,
            )
            deficit_sum = float(deficits.sum())
            probs = deficits / deficit_sum if deficit_sum > 0.0 else active_weights
            chosen_idx = int(rng.choice(active_indices, p=probs))
            name = source_names[chosen_idx]

            try:
                text = next(streams[name])
            except StopIteration:
                exhausted.add(name)
                continue

            ids = _tokenize_doc(tokenizer, text, eos_id)
            if not ids:
                continue

            remaining = target_tokens - writer.total_tokens
            if len(ids) > remaining:
                ids = ids[:remaining]

            added = writer.add_tokens(ids)
            token_counts[name] += added
            doc_counts[name] += 1
            pbar.update(added)
    finally:
        pbar.close()

    split_meta = writer.finalize()
    split_meta["source_token_counts"] = token_counts
    split_meta["source_doc_counts"] = doc_counts
    return split_meta, token_counts, doc_counts


def inspect_sources(sources: Sequence[SourceSpec]) -> None:
    """Fetch 1 sample from each configured HuggingFace stream to verify schema."""
    from datasets import load_dataset

    for spec in sources:
        print(
            f"[inspect] {spec.name}: repo={spec.repo_id} config={spec.config_name} "
            f"split={spec.split} col={spec.text_column}"
        )
        ds = load_dataset(
            spec.repo_id,
            name=spec.config_name,
            split=spec.split,
            streaming=True,
        )
        row = next(iter(ds))
        cols = list(row.keys())
        val = row.get(spec.text_column)
        preview = repr(val[:120]) if isinstance(val, str) else f"<{type(val).__name__}>"
        print(f"  columns={cols}")
        print(f"  has_text_col={spec.text_column in row}, preview={preview}")


def prepare_synthetic_shards(
    output_dir: Path,
    train_tokens: int,
    val_tokens: int,
    shard_size: int,
    vocab_size: int,
    seed: int,
) -> Dict[str, Any]:
    """Generate deterministic synthetic uint16 shards for offline tests."""
    rng = np.random.default_rng(seed)
    splits_meta: Dict[str, Any] = {}
    for split_name, n_toks in [("val", val_tokens), ("train", train_tokens)]:
        if n_toks <= 0:
            continue
        writer = ShardWriter(output_dir, split_name, shard_size, vocab_size)
        remaining = n_toks
        while remaining > 0:
            step = min(remaining, 1_000_000)
            arr = rng.integers(0, vocab_size, size=step, dtype=np.int64)
            writer.add_tokens(arr.tolist())
            remaining -= step
        split_meta = writer.finalize()
        split_meta["source_token_counts"] = {"synthetic": n_toks}
        split_meta["source_doc_counts"] = {"synthetic": 1}
        splits_meta[split_name] = split_meta

    manifest = {
        "tokenizer": DEFAULT_TOKENIZER,
        "vocab_size": vocab_size,
        "eos_token_id": 0,
        "dtype": "uint16",
        "seed": seed,
        "synthetic": True,
        "sources": [],
        "splits": splits_meta,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare deterministic uint16 pretraining shards."
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data/shards_dev"),
        help="Directory to store .bin shards and manifest.json.",
    )
    parser.add_argument(
        "--train_tokens",
        type=int,
        default=5_000_000,
        help="Hard cap on total training tokens to write (default: 5M dev slice).",
    )
    parser.add_argument(
        "--val_tokens",
        type=int,
        default=500_000,
        help="Hard cap on combined validation tokens to write (default: 500K).",
    )
    parser.add_argument(
        "--val_per_source_tokens",
        type=int,
        default=100_000,
        help=(
            "Optional per-source held-out validation tokens for domain PPL eval "
            "(0 to disable)."
        ),
    )
    parser.add_argument(
        "--shard_size",
        type=int,
        default=2_500_000,
        help="Maximum tokens per .bin shard (default: 2.5M = 5 MB per shard).",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=DEFAULT_TOKENIZER,
        help="HuggingFace tokenizer identifier.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for mixture sampling.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate synthetic tokens instead of streaming HuggingFace datasets.",
    )
    parser.add_argument(
        "--inspect_only",
        action="store_true",
        help="Inspect 1 sample from each configured HuggingFace stream and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    sources = list(DEFAULT_SOURCES)

    if args.inspect_only:
        inspect_sources(sources)
        return 0

    if args.synthetic:
        t0 = time.perf_counter()
        manifest = prepare_synthetic_shards(
            output_dir=args.output_dir,
            train_tokens=args.train_tokens,
            val_tokens=args.val_tokens,
            shard_size=args.shard_size,
            vocab_size=49152,
            seed=args.seed,
        )
        elapsed = time.perf_counter() - t0
        print(
            f"Prepared synthetic shards in {args.output_dir} ({elapsed:.2f}s): "
            f"train={manifest['splits'].get('train', {}).get('total_tokens', 0):,}, "
            f"val={manifest['splits'].get('val', {}).get('total_tokens', 0):,}"
        )
        return 0

    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    vocab_size = int(tokenizer.vocab_size)
    eos_id = int(tokenizer.eos_token_id)
    if vocab_size > 65535:
        raise ValueError(f"Tokenizer vocab_size={vocab_size} does not fit in uint16.")

    print(
        f"Loaded tokenizer '{args.tokenizer}' "
        f"(vocab_size={vocab_size}, eos_token_id={eos_id})"
    )

    streams: Dict[str, Iterator[str]] = {
        spec.name: _open_hf_stream(spec) for spec in sources
    }
    rng = np.random.default_rng(args.seed)
    splits_meta: Dict[str, Any] = {}

    # 1. Draw per-source held-out val shards first (strictly disjoint from train)
    if args.val_per_source_tokens > 0:
        for spec in sources:
            split_name = f"val_{spec.name}"
            meta, _, _ = _collect_split(
                output_dir=args.output_dir,
                split_name=split_name,
                target_tokens=args.val_per_source_tokens,
                shard_size=args.shard_size,
                sources=[spec],
                streams=streams,
                tokenizer=tokenizer,
                eos_id=eos_id,
                vocab_size=vocab_size,
                rng=rng,
            )
            splits_meta[split_name] = meta

    # 2. Draw combined mixture val split (strictly disjoint from per-source val and train)
    if args.val_tokens > 0:
        val_meta, _, _ = _collect_split(
            output_dir=args.output_dir,
            split_name="val",
            target_tokens=args.val_tokens,
            shard_size=args.shard_size,
            sources=sources,
            streams=streams,
            tokenizer=tokenizer,
            eos_id=eos_id,
            vocab_size=vocab_size,
            rng=rng,
        )
        splits_meta["val"] = val_meta

    # 3. Draw training split up to exact token cap
    if args.train_tokens > 0:
        train_meta, _, _ = _collect_split(
            output_dir=args.output_dir,
            split_name="train",
            target_tokens=args.train_tokens,
            shard_size=args.shard_size,
            sources=sources,
            streams=streams,
            tokenizer=tokenizer,
            eos_id=eos_id,
            vocab_size=vocab_size,
            rng=rng,
        )
        splits_meta["train"] = train_meta

    manifest = {
        "tokenizer": args.tokenizer,
        "vocab_size": vocab_size,
        "eos_token_id": eos_id,
        "dtype": "uint16",
        "seed": args.seed,
        "synthetic": False,
        "sources": [dataclasses.asdict(s) for s in sources],
        "splits": splits_meta,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print(f"Wrote shard manifest to {manifest_path} in {elapsed:.1f}s")
    for sname, smeta in splits_meta.items():
        print(
            f"  split={sname:16s} tokens={smeta['total_tokens']:>10,d} "
            f"shards={len(smeta['shards'])} "
            f"sources={smeta.get('source_token_counts', {})}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
