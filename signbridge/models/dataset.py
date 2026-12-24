"""PyTorch Dataset backed by the float16 numpy cache."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from signbridge.data.cache import load_cached
from signbridge.features.augment import apply_augmentations
from signbridge.features.extract import extract_features
from signbridge.features.preprocess import preprocess


def apply_temporal_mask(
    feats: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    max_width: int = 8,
    prob: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Randomly zero out a contiguous span of valid frames (SpecAugment-style)."""
    if rng.random() >= prob:
        return feats, mask
    valid_len = int(mask.sum())
    if valid_len <= 4:
        return feats, mask
    width = int(rng.integers(1, min(max_width, valid_len // 2) + 1))
    start = int(rng.integers(0, valid_len - width + 1))
    feats = feats.copy()
    mask = mask.copy()
    feats[start : start + width] = 0.0
    mask[start : start + width] = 0.0
    return feats, mask


class SignBridgeDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Dataset returning (features [T, D], mask [T], label scalar)."""

    def __init__(
        self,
        df: pd.DataFrame,
        cache_root: str | Path,
        max_len: int = 64,
        include_velocity: bool = True,
        augment: bool = False,
        drop_empty_hand_frames: bool = False,
        time_mask_prob: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.sequence_ids: list[int] = [int(x) for x in df["sequence_id"].tolist()]
        self.labels: list[int] = [int(x) for x in df["label"].tolist()]
        self.cache_root = Path(cache_root)
        self.max_len = max_len
        self.include_velocity = include_velocity
        self.augment = augment
        self.drop_empty_hand_frames = drop_empty_hand_frames
        self.time_mask_prob = time_mask_prob
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.sequence_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seq_id = self.sequence_ids[idx]
        label = self.labels[idx]
        raw = load_cached(self.cache_root, seq_id)
        seq, mask = preprocess(
            raw,
            max_len=self.max_len,
            drop_empty_hand_frames=self.drop_empty_hand_frames,
        )
        if self.augment:
            seq = apply_augmentations(seq, self.rng)
        feats = extract_features(seq, include_velocity=self.include_velocity)
        if self.augment and self.time_mask_prob > 0.0:
            feats, mask = apply_temporal_mask(
                feats, mask, self.rng, prob=self.time_mask_prob
            )
        return (
            torch.from_numpy(feats),
            torch.from_numpy(mask),
            torch.tensor(label, dtype=torch.long),
        )