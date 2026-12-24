"""Feature extraction turning (T, 95, 3) landmarks into flat model inputs."""

from __future__ import annotations

import numpy as np


def compute_velocity(seq: np.ndarray) -> np.ndarray:
    """First-order temporal difference along axis 0, padded with zero on frame 0."""
    vel = np.zeros_like(seq, dtype=np.float32)
    if seq.shape[0] > 1:
        vel[1:] = seq[1:] - seq[:-1]
    return vel


def extract_features(
    seq: np.ndarray,
    include_velocity: bool = True,
) -> np.ndarray:
    """Convert (T, 95, 3) landmarks into (T, D) float32 feature matrix.

    With include_velocity=True: D = 95 * 3 * 2 = 570.
    With include_velocity=False: D = 95 * 3 = 285.
    """
    t_len = seq.shape[0]
    pos_flat = seq.reshape(t_len, -1).astype(np.float32, copy=False)
    if not include_velocity:
        return pos_flat
    vel_flat = compute_velocity(seq).reshape(t_len, -1).astype(np.float32, copy=False)
    return np.concatenate([pos_flat, vel_flat], axis=1)