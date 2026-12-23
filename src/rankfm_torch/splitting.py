"""Time-based train/validation splitting utilities for out-of-sample evaluation.

The original rankfm has no splitting utilities at all -- these are new
capabilities required for proper out-of-sample recommender evaluation.
Two schemes are provided, each with both an in-memory and a disk-to-disk
streaming variant:

* :func:`split_by_time` / :func:`split_by_time_streaming` -- a single global
  cutoff timestamp.
* :func:`split_leave_last_n` / :func:`split_leave_last_n_streaming` -- the
  standard recommender-systems "leave-last-N-out" per-user holdout.
"""

from __future__ import annotations

import heapq
from pathlib import Path
from typing import Any

import pandas as pd

from rankfm_torch.data.streaming import FileFormat, discover_shards

# ----------------------------------------------------------------------------
# in-memory
# ----------------------------------------------------------------------------


def split_by_time(
    df: pd.DataFrame, time_col: str, cutoff: Any
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows by a global cutoff: `time_col < cutoff` -> train, `>= cutoff` -> valid."""
    is_valid = df[time_col] >= cutoff
    return df.loc[~is_valid].copy(), df.loc[is_valid].copy()


def split_leave_last_n(
    df: pd.DataFrame, user_col: str, time_col: str, n: int = 1
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-user holdout of the `n` most-recent (by `time_col`) interactions.

    Users with `<= n` total interactions have their entire history held out
    (nothing left to train on for that user) -- consistent with the streaming
    variant below.
    """
    ordered = df.sort_values(time_col, kind="stable")
    rank_from_latest = ordered.groupby(user_col).cumcount(ascending=False)
    is_valid = (rank_from_latest < n).reindex(df.index)
    return df.loc[~is_valid].copy(), df.loc[is_valid].copy()


# ----------------------------------------------------------------------------
# streaming (disk-to-disk, no full in-memory materialization)
# ----------------------------------------------------------------------------


def _read_shard(path: Path, format: FileFormat) -> pd.DataFrame:
    if format == "parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _write_shard(df: pd.DataFrame, out_dir: Path, name: str, format: FileFormat) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if format == "parquet":
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
    else:
        df.to_csv(out_dir / f"{name}.csv", index=False)


def split_by_time_streaming(
    path: Path,
    time_col: str,
    cutoff: Any,
    train_out: Path,
    valid_out: Path,
    format: FileFormat,
) -> None:
    """Disk-to-disk global-cutoff time split: a single pass, shard by shard.

    `path` may be a single file or a directory of `.parquet`/`.csv` shards
    (same sorted-glob discovery as `ChunkedFileSource`). Each shard is read,
    split by the stateless `time_col >= cutoff` predicate, and the two halves
    are written under `train_out`/`valid_out` with matching shard names -- no
    full-dataset materialization in memory at any point.
    """
    train_out, valid_out = Path(train_out), Path(valid_out)
    for shard_path in discover_shards(Path(path), format):
        shard_df = _read_shard(shard_path, format)
        is_valid = shard_df[time_col] >= cutoff
        _write_shard(shard_df.loc[~is_valid], train_out, shard_path.stem, format)
        _write_shard(shard_df.loc[is_valid], valid_out, shard_path.stem, format)


def split_leave_last_n_streaming(
    path: Path,
    user_col: str,
    time_col: str,
    train_out: Path,
    valid_out: Path,
    n: int = 1,
    format: FileFormat = "parquet",
) -> None:
    """Disk-to-disk per-user leave-last-`n`-out split, two passes, `O(num_users * n)` memory.

    Pass 1 streams every shard, maintaining a per-user bounded min-heap of the
    `n` largest timestamps seen (memory scales with the number of distinct
    users, not the number of rows), to derive each user's boundary timestamp
    -- the `n`-th largest value seen for that user. Pass 2 re-streams and
    routes each row to `valid_out` if `time_col >= boundary[user]`, else
    `train_out`.

    Note on ties: rows exactly at a user's boundary timestamp all route to
    `valid`, so a user with duplicate timestamps at the boundary may end up
    with slightly more than `n` valid rows -- an accepted, documented
    approximation of the exact-`n` in-memory `split_leave_last_n`, needed to
    keep this streaming variant's memory footprint independent of row count.
    """
    shards = discover_shards(Path(path), format)

    heaps: dict[Any, list[Any]] = {}
    for shard_path in shards:
        shard_df = _read_shard(shard_path, format)
        for user, timestamp in zip(shard_df[user_col], shard_df[time_col], strict=True):
            heap = heaps.setdefault(user, [])
            if len(heap) < n:
                heapq.heappush(heap, timestamp)
            elif timestamp > heap[0]:
                heapq.heapreplace(heap, timestamp)

    boundary = {user: heap[0] for user, heap in heaps.items() if heap}

    train_out, valid_out = Path(train_out), Path(valid_out)
    for shard_path in shards:
        shard_df = _read_shard(shard_path, format)
        cutoffs = shard_df[user_col].map(boundary)
        is_valid = shard_df[time_col] >= cutoffs
        _write_shard(shard_df.loc[~is_valid], train_out, shard_path.stem, format)
        _write_shard(shard_df.loc[is_valid], valid_out, shard_path.stem, format)
