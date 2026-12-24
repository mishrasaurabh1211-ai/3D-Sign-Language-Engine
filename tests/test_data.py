"""Synthetic unit tests for signbridge.data (no dataset required)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from signbridge.common.landmarks import LEFT_HAND, ROWS_PER_FRAME
from signbridge.data.cache import build_cache, load_cached
from signbridge.data.io import EXPECTED_N_CLASSES, load_sequence
from signbridge.data.splits import make_folds


def _write_fake_parquet(path: Path, n_frames: int = 3, nan_left_hand: bool = True) -> np.ndarray:
    rng = np.random.default_rng(0)
    data = rng.random((n_frames, ROWS_PER_FRAME, 3), dtype=np.float32)
    if nan_left_hand:
        data[:, LEFT_HAND[0] : LEFT_HAND[1], :] = np.nan
    flat = data.reshape(-1, 3)
    table = pa.table({"x": flat[:, 0], "y": flat[:, 1], "z": flat[:, 2]})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return data


def test_load_sequence_round_trip(tmp_path: Path) -> None:
    pq_path = tmp_path / "seq.parquet"
    expected = _write_fake_parquet(pq_path, n_frames=3, nan_left_hand=True)
    got = load_sequence(pq_path)
    assert got.shape == (3, ROWS_PER_FRAME, 3)
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, expected, equal_nan=True)


def test_load_sequence_invariant_violation(tmp_path: Path) -> None:
    pq_path = tmp_path / "bad.parquet"
    table = pa.table({"x": [0.0, 1.0], "y": [0.0, 1.0], "z": [0.0, 1.0]})
    pq.write_table(table, pq_path)
    with pytest.raises(ValueError, match="bad.parquet"):
        load_sequence(pq_path)


def test_cache_and_folds_round_trip(tmp_path: Path) -> None:
    data_root = tmp_path / "raw"
    cache_root = tmp_path / "cache"
    data_root.mkdir()

    sign_map = {f"sign_{i}": i for i in range(EXPECTED_N_CLASSES)}
    (data_root / "sign_to_prediction_index_map.json").write_text(
        json.dumps(sign_map), encoding="utf-8"
    )

    rows = []
    for i in range(2):
        rel = f"train_landmark_files/{100 + i}/{1000 + i}.parquet"
        _write_fake_parquet(data_root / rel, n_frames=3, nan_left_hand=True)
        rows.append(
            {
                "path": rel,
                "participant_id": 100 + i,
                "sequence_id": 1000 + i,
                "sign": f"sign_{i}",
            }
        )
    pd.DataFrame(rows).to_csv(data_root / "train.csv", index=False)

    index_df = build_cache(data_root, cache_root, workers=1)
    assert len(index_df) == 2
    assert np.isclose(index_df["nan_rate_left_hand"].iloc[0], 1.0)

    loaded = load_cached(cache_root, 1000)
    assert loaded.shape == (3, ROWS_PER_FRAME, 3)
    assert loaded.dtype == np.float32

    folds_df = make_folds(index_df, n_folds=2, seed=42)
    assert len(folds_df) == 2
    assert set(folds_df["fold"]) == {0, 1}