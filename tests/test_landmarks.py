"""Unit tests for landmark layout constants."""

from __future__ import annotations

from signbridge.common.landmarks import (
    FACE,
    HAND_CONNECTIONS,
    LEFT_HAND,
    LIPS,
    POSE,
    POSE_CONNECTIONS_UPPER,
    POSE_MIRROR_PAIRS,
    POSE_UPPER_BODY,
    RIGHT_HAND,
    ROWS_PER_FRAME,
)


def test_slices_contiguous_disjoint_and_cover_all_rows() -> None:
    slices = [FACE, LEFT_HAND, POSE, RIGHT_HAND]
    assert slices[0][0] == 0
    for (s1, e1), (s2, e2) in zip(slices, slices[1:], strict=False):
        assert s1 < e1
        assert e1 == s2
        assert s2 < e2
    assert slices[-1][1] == ROWS_PER_FRAME


def test_hand_connections_in_range() -> None:
    for i, j in HAND_CONNECTIONS:
        assert 0 <= i <= 20
        assert 0 <= j <= 20
        assert i != j


def test_lips_indices_unique_and_in_face_range() -> None:
    assert len(LIPS) == 40
    assert len(set(LIPS)) == 40
    for idx in LIPS:
        assert 0 <= idx <= 467


def test_pose_indices_in_range() -> None:
    for idx in POSE_UPPER_BODY:
        assert 0 <= idx <= 32
    for a, b in POSE_MIRROR_PAIRS:
        assert 0 <= a <= 32
        assert 0 <= b <= 32
    for a, b in POSE_CONNECTIONS_UPPER:
        assert 0 <= a <= 32
        assert 0 <= b <= 32