"""Deterministic memory-mapped uint16 token dataset and DataLoader.

Guarantees that Model A (Baseline) and Model B (Causal-SLM) consume the exact same
packed token stream, sequence boundaries, shuffle permutation, and token counts.
"""

from __future__ import annotations

import bisect
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler


def load_manifest(data_dir: Union[str, Path]) -> Dict[str, Any]:
    """Load `manifest.json` from a prepared shard directory."""
    manifest_path = Path(data_dir) / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Shard manifest not found at {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as f:
        return json.load(f)


class MemmapTokenDataset(Dataset[Tuple[torch.Tensor, torch.Tensor]]):
    """Memory-mapped uint16 causal-LM dataset with exact sequence packing.

    Each shard `.bin` is a flat little-endian `uint16` token array. Within each shard
    of length `L`, sequences are packed contiguously with stride `seq_len`:
        x = shard[i * seq_len : (i + 1) * seq_len]
        y = shard[i * seq_len + 1 : (i + 1) * seq_len + 1]
    yielding `(L - 1) // seq_len` packed `(x, y)` pairs per shard.
    """

    def __init__(
        self,
        shard_paths: Sequence[Union[str, Path]],
        seq_len: int = 2048,
        dtype: np.dtype = np.dtype("<u2"),
        manifest: Optional[Dict[str, Any]] = None,
    ) -> None:
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")
        if not shard_paths:
            raise ValueError("shard_paths must be non-empty")

        self.seq_len = int(seq_len)
        self.dtype = np.dtype(dtype)
        self.manifest = manifest
        self.shard_paths: List[Path] = [Path(p) for p in shard_paths]

        self._shard_token_counts: List[int] = []
        self._shard_seq_counts: List[int] = []
        self._cum_seq_counts: List[int] = []
        # Lazily opened memmaps so the Dataset stays pickle-friendly across workers.
        self._memmaps: List[Optional[np.memmap]] = []

        running_seqs = 0
        itemsize = self.dtype.itemsize
        for path in self.shard_paths:
            if not path.exists():
                raise FileNotFoundError(f"Token shard not found: {path}")
            nbytes = path.stat().st_size
            if nbytes % itemsize != 0:
                raise ValueError(
                    f"Shard {path} size ({nbytes} bytes) is not a multiple of "
                    f"dtype itemsize ({itemsize})"
                )
            n_tokens = nbytes // itemsize
            n_seqs = max(0, (n_tokens - 1) // self.seq_len)
            self._shard_token_counts.append(n_tokens)
            self._shard_seq_counts.append(n_seqs)
            running_seqs += n_seqs
            self._cum_seq_counts.append(running_seqs)
            self._memmaps.append(None)

        if running_seqs == 0:
            raise ValueError(
                f"No complete sequences of length {self.seq_len} (+1 target) found "
                f"across {len(self.shard_paths)} shard(s) "
                f"(total_raw_tokens={sum(self._shard_token_counts)})."
            )

    @classmethod
    def from_manifest(
        cls,
        data_dir: Union[str, Path],
        split: str = "train",
        seq_len: int = 2048,
    ) -> "MemmapTokenDataset":
        """Construct a dataset for a named split using `manifest.json`."""
        base = Path(data_dir)
        manifest = load_manifest(base)
        splits = manifest.get("splits", {})
        if split not in splits:
            available = sorted(splits.keys())
            raise KeyError(
                f"Split '{split}' not found in {base / 'manifest.json'}. "
                f"Available splits: {available}"
            )
        shard_entries = splits[split]["shards"]
        shard_paths = [base / entry["filename"] for entry in shard_entries]
        dtype_str = manifest.get("dtype", "uint16")
        dtype = np.dtype("<u2") if dtype_str == "uint16" else np.dtype(dtype_str)
        return cls(
            shard_paths=shard_paths,
            seq_len=seq_len,
            dtype=dtype,
            manifest=manifest,
        )

    @property
    def total_raw_tokens(self) -> int:
        """Total uint16 tokens stored across all shards in this dataset."""
        return sum(self._shard_token_counts)

    @property
    def usable_tokens(self) -> int:
        """Exact number of training target tokens yielded per full pass."""
        return len(self) * self.seq_len

    def _get_memmap(self, shard_idx: int) -> np.memmap:
        mm = self._memmaps[shard_idx]
        if mm is None:
            mm = np.memmap(
                self.shard_paths[shard_idx],
                dtype=self.dtype,
                mode="r",
            )
            self._memmaps[shard_idx] = mm
        return mm

    def __len__(self) -> int:
        return self._cum_seq_counts[-1]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        total = len(self)
        if idx < 0:
            idx += total
        if idx < 0 or idx >= total:
            raise IndexError(f"Sequence index {idx} out of range [0, {total})")

        shard_idx = bisect.bisect_right(self._cum_seq_counts, idx)
        prev_cum = self._cum_seq_counts[shard_idx - 1] if shard_idx > 0 else 0
        local_seq_idx = idx - prev_cum

        start = local_seq_idx * self.seq_len
        mm = self._get_memmap(shard_idx)
        # Copy slice into a contiguous int64 tensor for PyTorch embedding / CE ops
        chunk = np.asarray(mm[start : start + self.seq_len + 1], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1].copy())
        y = torch.from_numpy(chunk[1:].copy())
        return x, y

    def close(self) -> None:
        """Release underlying memmap handles (important on Windows before file deletion)."""
        for i, mm in enumerate(self._memmaps):
            if mm is not None:
                if hasattr(mm, "_mmap") and mm._mmap is not None:
                    mm._mmap.close()
                self._memmaps[i] = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class DeterministicSequenceSampler(Sampler[int]):
    """Seeded, resumable sequence sampler shared across models.

    Produces the exact same sequence ordering given `(num_samples, seed, epoch, shuffle)`,
    and supports skipping the first `start_index` sequences for exact checkpoint resume.
    """

    def __init__(
        self,
        num_samples: int,
        seed: int = 42,
        shuffle: bool = True,
        epoch: int = 0,
        start_index: int = 0,
    ) -> None:
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")
        if start_index < 0 or start_index > num_samples:
            raise ValueError(
                f"start_index ({start_index}) must be in [0, {num_samples}]"
            )
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.epoch = int(epoch)
        self.start_index = int(start_index)

    def set_epoch(self, epoch: int, start_index: int = 0) -> None:
        self.epoch = int(epoch)
        self.start_index = int(start_index)

    def __iter__(self) -> Iterator[int]:
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self.epoch)
            order = rng.permutation(self.num_samples)
        else:
            order = np.arange(self.num_samples, dtype=np.int64)
        for idx in order[self.start_index :]:
            yield int(idx)

    def __len__(self) -> int:
        return self.num_samples - self.start_index


def create_dataloader(
    data_dir: Union[str, Path],
    split: str = "train",
    seq_len: int = 2048,
    batch_size: int = 4,
    seed: int = 42,
    shuffle: bool = True,
    epoch: int = 0,
    start_sequence: int = 0,
    num_workers: int = 0,
    drop_last: bool = True,
    pin_memory: Optional[bool] = None,
) -> Tuple[DataLoader[Tuple[torch.Tensor, torch.Tensor]], MemmapTokenDataset]:
    """Create a deterministic DataLoader for a prepared shard split.

    Returns:
        `(dataloader, dataset)` so callers can inspect `dataset.usable_tokens`,
        `dataset.manifest`, and call `dataset.close()` when finished.
    """
    dataset = MemmapTokenDataset.from_manifest(
        data_dir=data_dir,
        split=split,
        seq_len=seq_len,
    )
    sampler = DeterministicSequenceSampler(
        num_samples=len(dataset),
        seed=seed,
        shuffle=shuffle,
        epoch=epoch,
        start_index=start_sequence,
    )
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=pin_memory,
    )
    return loader, dataset
