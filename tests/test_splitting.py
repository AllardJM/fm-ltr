"""Time-based split utilities: in-memory correctness, and streaming variants
producing identical results to their in-memory counterparts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rankfm_torch.splitting import (
    split_by_time,
    split_by_time_streaming,
    split_leave_last_n,
    split_leave_last_n_streaming,
)


def _pairs(df: pd.DataFrame) -> set[tuple[int, int]]:
    return set(zip(df["user_id"], df["item_id"], strict=True))


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 3],
            "item_id": [10, 11, 12, 20, 21, 30],
            "ts": [1, 2, 3, 1, 5, 1],
        }
    )


def test_split_by_time_cutoff() -> None:
    df = _sample_df()
    train, valid = split_by_time(df, "ts", cutoff=3)

    assert set(train["ts"]) == {1, 2}
    assert set(valid["ts"]) == {3, 5}
    assert len(train) + len(valid) == len(df)


def test_split_by_time_all_train_when_cutoff_beyond_max() -> None:
    df = _sample_df()
    train, valid = split_by_time(df, "ts", cutoff=100)
    assert len(valid) == 0
    assert len(train) == len(df)


def test_split_leave_last_n_default() -> None:
    df = _sample_df()
    train, valid = split_leave_last_n(df, "user_id", "ts", n=1)

    # user 1's last (ts=3, item=12) held out; user 2's last (ts=5, item=21);
    # user 3's only row held out
    assert _pairs(valid) == {(1, 12), (2, 21), (3, 30)}
    assert _pairs(train) == {(1, 10), (1, 11), (2, 20)}
    assert len(train) + len(valid) == len(df)


def test_split_leave_last_n_user_with_fewer_than_n_rows_all_held_out() -> None:
    df = _sample_df()
    # user 3 has only 1 row total; n=2 should hold out everything for that user
    train, valid = split_leave_last_n(df, "user_id", "ts", n=2)
    user_3_train = train[train["user_id"] == 3]
    user_3_valid = valid[valid["user_id"] == 3]
    assert len(user_3_train) == 0
    assert len(user_3_valid) == 1


@pytest.mark.parametrize("fmt", ["parquet", "csv"])
def test_split_by_time_streaming_matches_in_memory(tmp_path: Path, fmt: str) -> None:
    df = _sample_df()
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    chunks = [df.iloc[rows] for rows in np.array_split(np.arange(len(df)), 3)]
    for idx, chunk in enumerate(chunks):
        path = src_dir / f"part-{idx}.{('parquet' if fmt == 'parquet' else 'csv')}"
        if fmt == "parquet":
            chunk.to_parquet(path, index=False)
        else:
            chunk.to_csv(path, index=False)

    train_out, valid_out = tmp_path / "train", tmp_path / "valid"
    split_by_time_streaming(
        src_dir, "ts", cutoff=3, train_out=train_out, valid_out=valid_out, format=fmt
    )

    read = pd.read_parquet if fmt == "parquet" else pd.read_csv
    train_streamed = pd.concat(
        [read(p) for p in sorted(train_out.glob(f"*.{fmt}"))], ignore_index=True
    )
    valid_streamed = pd.concat(
        [read(p) for p in sorted(valid_out.glob(f"*.{fmt}"))], ignore_index=True
    )

    train_mem, valid_mem = split_by_time(df, "ts", cutoff=3)

    assert _pairs(train_streamed) == _pairs(train_mem)
    assert _pairs(valid_streamed) == _pairs(valid_mem)


@pytest.mark.parametrize("fmt", ["parquet", "csv"])
def test_split_leave_last_n_streaming_matches_in_memory(tmp_path: Path, fmt: str) -> None:
    df = _sample_df()
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    chunks = [df.iloc[rows] for rows in np.array_split(np.arange(len(df)), 2)]
    for idx, chunk in enumerate(chunks):
        path = src_dir / f"part-{idx}.{fmt}"
        if fmt == "parquet":
            chunk.to_parquet(path, index=False)
        else:
            chunk.to_csv(path, index=False)

    train_out, valid_out = tmp_path / "train", tmp_path / "valid"
    split_leave_last_n_streaming(
        src_dir, "user_id", "ts", train_out=train_out, valid_out=valid_out, n=1, format=fmt
    )

    read = pd.read_parquet if fmt == "parquet" else pd.read_csv
    train_streamed = pd.concat(
        [read(p) for p in sorted(train_out.glob(f"*.{fmt}"))], ignore_index=True
    )
    valid_streamed = pd.concat(
        [read(p) for p in sorted(valid_out.glob(f"*.{fmt}"))], ignore_index=True
    )

    train_mem, valid_mem = split_leave_last_n(df, "user_id", "ts", n=1)

    assert _pairs(train_streamed) == _pairs(train_mem)
    assert _pairs(valid_streamed) == _pairs(valid_mem)
