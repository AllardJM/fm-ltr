"""ChunkedFileSource against a folder of shards: shard-boundary invariance --
splitting the same data across different numbers of shard files must produce
an identical IdIndex/ObservedItems as a single in-memory dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rankfm_torch.data.in_memory import InMemorySource
from rankfm_torch.data.streaming import ChunkedFileSource
from rankfm_torch.dataset import Dataset


def _make_df(n: int, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "user_id": rng.integers(0, 12, size=n),
            "item_id": rng.integers(0, 18, size=n),
        }
    )


def _write_shards(df: pd.DataFrame, out_dir: Path, num_shards: int, fmt: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    row_groups = np.array_split(np.arange(len(df)), num_shards)
    chunks = [df.iloc[rows] for rows in row_groups]
    for idx, chunk in enumerate(chunks):
        if fmt == "parquet":
            chunk.to_parquet(out_dir / f"part-{idx:03d}.parquet", index=False)
        else:
            chunk.to_csv(out_dir / f"part-{idx:03d}.csv", index=False)


@pytest.mark.parametrize("num_shards", [1, 2, 5])
@pytest.mark.parametrize("fmt", ["parquet", "csv"])
def test_sharded_folder_matches_in_memory(tmp_path: Path, num_shards: int, fmt: str) -> None:
    df = _make_df(100)
    shard_dir = tmp_path / f"shards_{fmt}_{num_shards}"
    _write_shards(df, shard_dir, num_shards, fmt)

    in_memory = Dataset.build(InMemorySource.from_interactions(df))
    streamed = Dataset.build(
        ChunkedFileSource(
            path=shard_dir, format=fmt, user_col="user_id", item_col="item_id", chunk_size=17
        )
    )

    assert list(in_memory.user_index.ids) == list(streamed.user_index.ids)
    assert list(in_memory.item_index.ids) == list(streamed.item_index.ids)
    assert np.array_equal(in_memory.observed.keys, streamed.observed.keys)
    assert len(in_memory) == len(streamed)


def test_sharded_folder_no_matching_files_raises(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    source = ChunkedFileSource(
        path=empty_dir, format="parquet", user_col="user_id", item_col="item_id"
    )
    with pytest.raises(FileNotFoundError):
        list(source.iter_chunks())
