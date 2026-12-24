"""Training-time landmark augmentations."""

from __future__ import annotations

import numpy as np

from signbridge.common.landmarks import POSE_MIRROR_PAIRS, POSE_UPPER_BODY
from signbridge.features.preprocess import SUB_LEFT_HAND, SUB_POSE, SUB_RIGHT_HAND

_POSE_LOCAL_INDEX: dict[int, int] = {idx: pos for pos, idx in enumerate(POSE_UPPER_BODY)}
_SUB_POSE_MIRROR: list[tuple[int, int]] = [
    (SUB_POSE[0] + _POSE_LOCAL_INDEX[a], SUB_POSE[0] + _POSE_LOCAL_INDEX[b])
    for a, b in POSE_MIRROR_PAIRS
    if a in _POSE_LOCAL_INDEX and b in _POSE_LOCAL_INDEX
]


def horizontal_flip(seq: np.ndarray) -> np.ndarray:
    """Mirror (T, 95, 3) across x=0 and swap left/right hand & pose pairs."""
    out = seq.copy()
    out[:, :, 0] *= -1.0

    lh_s, lh_e = SUB_LEFT_HAND
    rh_s, rh_e = SUB_RIGHT_HAND
    lh_copy = out[:, lh_s:lh_e, :].copy()
    out[:, lh_s:lh_e, :] = out[:, rh_s:rh_e, :]
    out[:, rh_s:rh_e, :] = lh_copy

    for i, j in _SUB_POSE_MIRROR:
        tmp = out[:, i, :].copy()
        out[:, i, :] = out[:, j, :]
        out[:, j, :] = tmp

    return out


def random_affine(
    seq: np.ndarray,
    rng: np.random.Generator,
    scale_range: tuple[float, float] = (0.85, 1.15),
    shift_std: float = 0.05,
) -> np.ndarray:
    """Apply isotropic scale and small xyz translation."""
    scale = float(rng.uniform(scale_range[0], scale_range[1]))
    shift = rng.normal(0.0, shift_std, size=(1, 1, 3)).astype(np.float32)
    res: np.ndarray = (seq * scale + shift).astype(np.float32, copy=False)
    return res


def add_gaussian_noise(
    seq: np.ndarray,
    rng: np.random.Generator,
    std: float = 0.01,
) -> np.ndarray:
    """Add small Gaussian jitter to normalized coordinates."""
    noise = rng.normal(0.0, std, size=seq.shape).astype(np.float32)
    res: np.ndarray = (seq + noise).astype(np.float32, copy=False)
    return res


def apply_augmentations(
    seq: np.ndarray,
    rng: np.random.Generator,
    flip_prob: float = 0.5,
    affine_prob: float = 0.8,
    noise_prob: float = 0.5,
) -> np.ndarray:
    """Apply a randomized training augmentation pipeline to (T, 95, 3)."""
    out = seq
    if rng.random() < flip_prob:
        out = horizontal_flip(out)
    if rng.random() < affine_prob:
        out = random_affine(out, rng)
    if rng.random() < noise_prob:
        out = add_gaussian_noise(out, rng)
    return out