"""Exploratory data analysis script over the cached dataset index."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=(
            "Compute EDA summary from data/cache/index.parquet."
        ))
    parser.add_argument("--cache-root", type=Path, default=Path("data/cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/eda"))
    args = parser.parse_args()

    index_path = args.cache_root / "index.parquet"
    df = pd.read_parquet(index_path)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    lengths = df["n_frames"].to_numpy()
    sign_counts = df["sign"].value_counts()
    part_counts = df["participant_id"].value_counts().sort_index()

    summary = {
        "n_sequences": int(len(df)),
        "n_signs": int(df["sign"].nunique()),
        "n_participants": int(df["participant_id"].nunique()),
        "frame_length_percentiles": {
            "p1": float(np.percentile(lengths, 1)),
            "p10": float(np.percentile(lengths, 10)),
            "p50": float(np.percentile(lengths, 50)),
            "p90": float(np.percentile(lengths, 90)),
            "p99": float(np.percentile(lengths, 99)),
            "max": int(lengths.max()),
        },
        "nan_rate_mean": {
            "face": float(df["nan_rate_face"].mean()),
            "left_hand": float(df["nan_rate_left_hand"].mean()),
            "pose": float(df["nan_rate_pose"].mean()),
            "right_hand": float(df["nan_rate_right_hand"].mean()),
        },
        "sequences_per_sign": {
            "min": int(sign_counts.min()),
            "median": float(sign_counts.median()),
            "max": int(sign_counts.max()),
        },
        "sequences_per_participant": {str(k): int(v) for k, v in part_counts.items()},
    }

    out_json = args.out_dir / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(str(out_json))


if __name__ == "__main__":
    main()