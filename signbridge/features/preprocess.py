"""Landmark subsetting, normalization, and temporal resampling."""

from __future__ import annotations

import numpy as np

from signbridge.common.landmarks import (
    FACE,
    LEFT_HAND,
    LIPS,
    POSE,
    POSE_UPPER_BODY,
    RIGHT_HAND,
)

# Selected landmark indices inside the raw 543-point array:
# 40 lips + 21 left hand + 21 right hand + 13 upper pose = 95 landmarks
LIPS_IDX: np.ndarray = np.array([FACE[0] + i for i in LIPS], dtype=np.int64)
LH_IDX: np.ndarray = np.arange(LEFT_HAND[0], LEFT_HAND[1], dtype=np.int64)
RH_IDX: np.ndarray = np.arange(RIGHT_HAND[0], RIGHT_HAND[1], dtype=np.int64)
POSE_IDX: np.ndarray = np.array([POSE[0] + i for i in POSE_UPPER_BODY], dtype=np.int64)

SELECTED_INDICES: np.ndarray = np.concatenate([LIPS_IDX, LH_IDX, RH_IDX, POSE_IDX])
N_SELECTED: int = len(SELECTED_INDICES)  # 95

# Slices inside the 95-landmark subset
SUB_LIPS: tuple[int, int] = (0, len(LIPS_IDX))
SUB_LEFT_HAND: tuple[int, int] = (SUB_LIPS[1], SUB_LIPS[1] + len(LH_IDX))
SUB_RIGHT_HAND: tuple[int, int] = (SUB_LEFT_HAND[1], SUB_LEFT_HAND[1] + len(RH_IDX))
SUB_POSE: tuple[int, int] = (SUB_RIGHT_HAND[1], SUB_RIGHT_HAND[1] + len(POSE_IDX))


def subset_landmarks(seq: np.ndarray) -> np.ndarray:
    """Slice raw (T, 543, 3) sequence down to (T, 95, 3)."""
    return seq[:, SELECTED_INDICES, :].astype(np.float32, copy=False)


def normalize_sequence(sub: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Center and scale (T, 95, 3) sequence using shoulder midpoint or global valid stats."""
    out = sub.copy()
    pose_start = SUB_POSE[0]
    # POSE_UPPER_BODY = [0, 11, 12, ...], so left shoulder = index 1, right shoulder = index 2
    ls = out[:, pose_start + 1, :]
    rs = out[:, pose_start + 2, :]

    valid_shoulders = np.isfinite(ls).all(axis=1) & np.isfinite(rs).all(axis=1)
    if valid_shoulders.any():
        center = np.nanmedian(0.5 * (ls[valid_shoulders] + rs[valid_shoulders]), axis=0)
        diffs = ls[valid_shoulders] - rs[valid_shoulders]
        scale = float(np.nanmedian(np.linalg.norm(diffs, axis=1)))
    else:
        valid_pts = out[np.isfinite(out).all(axis=2)]
        if valid_pts.size == 0:
            return np.zeros_like(out, dtype=np.float32)
        center = np.median(valid_pts, axis=0)
        scale = float(np.std(valid_pts))

    if not np.isfinite(scale) or scale < eps:
        scale = 1.0

    res: np.ndarray = (out - center[None, None, :]) / scale
    return res


def resample_or_pad(
    sub: np.ndarray,
    max_len: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample (if T > max_len) or zero-pad (if T < max_len) to (max_len, 95, 3).

    Returns (sequence, mask) where mask is (max_len,) float32 with 1.0 for valid frames.
    """
    t_len = sub.shape[0]
    if t_len == 0:
        return (
            np.zeros((max_len, N_SELECTED, 3), dtype=np.float32),
            np.zeros((max_len,), dtype=np.float32),
        )

    if t_len > max_len:
        idx = np.linspace(0, t_len - 1, max_len).round().astype(np.int64)
        out = sub[idx]
        mask = np.ones((max_len,), dtype=np.float32)
        return out, mask

    out = np.zeros((max_len, N_SELECTED, 3), dtype=np.float32)
    mask = np.zeros((max_len,), dtype=np.float32)
    out[:t_len] = sub
    mask[:t_len] = 1.0
    return out, mask


def preprocess(
    raw_seq: np.ndarray,
    max_len: int = 64,
    drop_empty_hand_frames: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Full deterministic preprocessing from (T, 543, 3) to (max_len, 95, 3) + mask.

    NaNs are replaced with 0.0 after normalization so downstream models receive finite tensors.
    """
    sub = subset_landmarks(raw_seq)

    if drop_empty_hand_frames:
        lh = sub[:, SUB_LEFT_HAND[0] : SUB_LEFT_HAND[1], :]
        rh = sub[:, SUB_RIGHT_HAND[0] : SUB_RIGHT_HAND[1], :]
        has_hand = np.isfinite(lh).any(axis=(1, 2)) | np.isfinite(rh).any(axis=(1, 2))
        if has_hand.any():
            sub = sub[has_hand]

    sub = normalize_sequence(sub)
    sub = np.nan_to_num(sub, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    return resample_or_pad(sub, max_len=max_len)