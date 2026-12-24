"""Unit tests for signbridge.features."""

from __future__ import annotations

import numpy as np

from signbridge.common.landmarks import LEFT_HAND, POSE, RIGHT_HAND, ROWS_PER_FRAME
from signbridge.features.augment import apply_augmentations, horizontal_flip
from signbridge.features.extract import extract_features
from signbridge.features.preprocess import (
    N_SELECTED,
    SUB_LEFT_HAND,
    SUB_RIGHT_HAND,
    preprocess,
)


def _make_fake_raw(t_len: int = 20, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.normal(0.5, 0.1, size=(t_len, ROWS_PER_FRAME, 3)).astype(np.float32)
    # Give valid shoulders so shoulder normalization path runs
    raw[:, POSE[0] + 11, :] = np.array([0.3, 0.5, 0.0], dtype=np.float32)
    raw[:, POSE[0] + 12, :] = np.array([0.7, 0.5, 0.0], dtype=np.float32)
    # Simulate some missing hand frames
    raw[:5, LEFT_HAND[0] : LEFT_HAND[1], :] = np.nan
    raw[2:4, RIGHT_HAND[0] : RIGHT_HAND[1], :] = np.nan
    return raw


def test_preprocess_pad_and_mask() -> None:
    raw = _make_fake_raw(t_len=12)
    seq, mask = preprocess(raw, max_len=64)
    assert seq.shape == (64, N_SELECTED, 3)
    assert seq.dtype == np.float32
    assert mask.shape == (64,)
    assert np.isfinite(seq).all()
    assert mask[:12].sum() == 12.0
    assert mask[12:].sum() == 0.0


def test_preprocess_resample_long_sequence() -> None:
    raw = _make_fake_raw(t_len=120)
    seq, mask = preprocess(raw, max_len=64)
    assert seq.shape == (64, N_SELECTED, 3)
    assert mask.sum() == 64.0
    assert np.isfinite(seq).all()


def test_horizontal_flip_is_involution_and_swaps_hands() -> None:
    raw = _make_fake_raw(t_len=10)
    seq, _ = preprocess(raw, max_len=16)
    flipped = horizontal_flip(seq)
    double_flipped = horizontal_flip(flipped)
    np.testing.assert_allclose(double_flipped, seq, atol=1e-6)

    lh_s, lh_e = SUB_LEFT_HAND
    rh_s, rh_e = SUB_RIGHT_HAND
    np.testing.assert_allclose(
        flipped[:, lh_s:lh_e, 0],
        -seq[:, rh_s:rh_e, 0],
        atol=1e-6,
    )


def test_augment_and_extract_shapes() -> None:
    raw = _make_fake_raw(t_len=16)
    seq, _ = preprocess(raw, max_len=32)
    rng = np.random.default_rng(42)
    aug = apply_augmentations(seq, rng)
    assert aug.shape == seq.shape
    assert np.isfinite(aug).all()

    feats_pos = extract_features(aug, include_velocity=False)
    feats_vel = extract_features(aug, include_velocity=True)
    assert feats_pos.shape == (32, N_SELECTED * 3)
    assert feats_vel.shape == (32, N_SELECTED * 6)
    assert np.isfinite(feats_vel).all()