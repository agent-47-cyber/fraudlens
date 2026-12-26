"""Reproducible before/after audit of the biased similar_cases.parquet base-rate bug.

Compares top-5 nearest training neighbors on `artifacts/test_replay.parquet`
(1,800 legitimate + 200 fraudulent held-out transactions) between:
  - BEFORE (commit 4accf1c): 5,968 frauds + 15,000 legits (28.46% fraud base rate)
  - AFTER  (current HEAD):   100,000 uniform random training rows (0.59% fraud base rate)

Usage:
  python -m ml.compare_similar_cases_bug
"""

from __future__ import annotations

import argparse
import io
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shared.features import NUMERIC_FEATURES


def load_parquet_from_git(rev_spec: str) -> pd.DataFrame:
    raw = subprocess.check_output(["git", "show", rev_spec])
    return pd.read_parquet(io.BytesIO(raw))


def evaluate_similar_pool(
    sim_df: pd.DataFrame,
    replay_df: pd.DataFrame,
    k: int = 5,
    chunk_size: int = 100,
) -> dict[str, Any]:
    """Run the exact distance metric from `api/app/scoring.py:ScoringEngine.find_similar_cases`."""
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    sim_cols = []
    for col in NUMERIC_FEATURES:
        vals = sim_df[col].to_numpy(dtype=np.float64)
        mean = float(np.mean(vals))
        std = float(np.std(vals)) or 1.0
        means[col] = mean
        stds[col] = std
        sim_cols.append((vals - mean) / std)

    sim_mat = np.column_stack(sim_cols)  # (N_pool, 9)
    sim_cats = sim_df["category"].astype(str).to_numpy()
    sim_labels = sim_df["is_fraud"].to_numpy(dtype=np.int64)

    q_cols = [
        (replay_df[col].to_numpy(dtype=np.float64) - means[col]) / stds[col]
        for col in NUMERIC_FEATURES
    ]
    q_mat = np.column_stack(q_cols)  # (N_replay, 9)
    q_cats = replay_df["category"].astype(str).to_numpy()
    q_labels = replay_df["is_fraud"].to_numpy(dtype=np.int64)

    fraud_neighbor_counts = np.zeros(len(replay_df), dtype=np.int64)
    for start in range(0, len(replay_df), chunk_size):
        end = min(start + chunk_size, len(replay_df))
        # Exact Euclidean distance + 0.5 penalty when category differs
        diff = sim_mat[None, :, :] - q_mat[start:end, None, :]
        dists = np.linalg.norm(diff, axis=2)
        cat_penalty = np.where(sim_cats[None, :] == q_cats[start:end, None], 0.0, 0.5)
        dists = dists + cat_penalty
        top_idx = np.argsort(dists, axis=1)[:, :k]
        fraud_neighbor_counts[start:end] = sim_labels[top_idx].sum(axis=1)

    legit_mask = q_labels == 0
    fraud_mask = q_labels == 1
    legit_total = int(legit_mask.sum())
    fraud_total = int(fraud_mask.sum())
    legit_with_1plus = int((fraud_neighbor_counts[legit_mask] >= 1).sum())
    fraud_with_3plus = int((fraud_neighbor_counts[fraud_mask] >= 3).sum())

    pool_rows = len(sim_df)
    pool_frauds = int(sim_labels.sum())
    return {
        "pool_rows": pool_rows,
        "pool_frauds": pool_frauds,
        "pool_legits": pool_rows - pool_frauds,
        "pool_fraud_rate": pool_frauds / max(pool_rows, 1),
        "legit_total": legit_total,
        "legit_with_1plus_fraud": legit_with_1plus,
        "legit_with_1plus_pct": legit_with_1plus / max(legit_total, 1),
        "fraud_total": fraud_total,
        "fraud_with_3plus_fraud": fraud_with_3plus,
        "fraud_with_3plus_pct": fraud_with_3plus / max(fraud_total, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit before/after similar_cases.parquet base-rate fix.")
    parser.add_argument(
        "--before-rev",
        default="4accf1c:artifacts/similar_cases.parquet",
        help="Git revision:path for the biased similar_cases.parquet (default: 4accf1c:artifacts/similar_cases.parquet)",
    )
    parser.add_argument(
        "--before-file",
        default=None,
        help="Optional local parquet file path override instead of --before-rev",
    )
    parser.add_argument(
        "--after-file",
        default="artifacts/similar_cases.parquet",
        help="Path to the fixed unbiased similar_cases.parquet",
    )
    parser.add_argument(
        "--replay-file",
        default="artifacts/test_replay.parquet",
        help="Path to held-out test_replay.parquet",
    )
    parser.add_argument("--k", type=int, default=5, help="Number of nearest neighbors (default: 5)")
    args = parser.parse_args()

    replay_df = pd.read_parquet(Path(args.replay_file))
    before_df = (
        pd.read_parquet(Path(args.before_file))
        if args.before_file
        else load_parquet_from_git(args.before_rev)
    )
    after_df = pd.read_parquet(Path(args.after_file))

    before = evaluate_similar_pool(before_df, replay_df, k=args.k)
    after = evaluate_similar_pool(after_df, replay_df, k=args.k)

    print("Similar-Cases Base-Rate Bug Audit (held-out test_replay.parquet)")
    print("=" * 72)
    print(f"{'Metric':<42} | {'Before (4accf1c)':>14} | {'After (HEAD)':>12}")
    print("-" * 72)
    print(
        f"{'Pool rows (train split only)':<42} | "
        f"{before['pool_rows']:>14,} | {after['pool_rows']:>12,}"
    )
    print(
        f"{'Pool fraud count (fraud base rate)':<42} | "
        f"{before['pool_frauds']:>5,} ({before['pool_fraud_rate']*100:5.2f}%) | "
        f"{after['pool_frauds']:>3,} ({after['pool_fraud_rate']*100:4.2f}%)"
    )
    legit_label = f"Legit rows ({before['legit_total']:,}) with >=1 fraud in top-{args.k}"
    fraud_label = f"Fraud rows ({before['fraud_total']:,}) with >=3 frauds in top-{args.k}"
    print(
        f"{legit_label:<42} | "
        f"{before['legit_with_1plus_fraud']:>5,} ({before['legit_with_1plus_pct']*100:5.2f}%) | "
        f"{after['legit_with_1plus_fraud']:>3,} ({after['legit_with_1plus_pct']*100:4.2f}%)"
    )
    print(
        f"{fraud_label:<42} | "
        f"{before['fraud_with_3plus_fraud']:>5,} ({before['fraud_with_3plus_pct']*100:5.2f}%) | "
        f"{after['fraud_with_3plus_fraud']:>3,} ({after['fraud_with_3plus_pct']*100:4.2f}%)"
    )


if __name__ == "__main__":
    main()
