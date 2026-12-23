"""ChunkedFileSource(format='parquet'): cross-backend parity against InMemorySource,
across varying chunk sizes, for a single file."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rankfm_torch.data.in_memory import InMemorySource
from rankfm_torch.data.streaming import ChunkedFileSource
from rankfm_torch.dataset import Dataset


def _make_df(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "user_id": rng.integers(0, 20, size=n),
            "item_id": rng.integers(0, 30, size=n),
            "weight": rng.uniform(0.5, 2.0, size=n),
        }
    )


@pytest.mark.parametrize("chunk_size", [1, 7, 50, 10_000])
def test_parquet_single_file_matches_in_memory(tmp_path: Path, chunk_size: int) -> None:
    df = _make_df(97)
    path = tmp_path / "interactions.parquet"
    df.to_parquet(path, index=False)

    in_memory = Dataset.build(
        InMemorySource.from_interactions(df[["user_id", "item_id"]], sample_weight=df["weight"])
    )
    streamed = Dataset.build(
        ChunkedFileSource(
            path=path,
            format="parquet",
            user_col="user_id",
            item_col="item_id",
            sample_weight_col="weight",
            chunk_size=chunk_size,
        )
    )

    assert list(in_memory.user_index.ids) == list(streamed.user_index.ids)
    assert list(in_memory.item_index.ids) == list(streamed.item_index.ids)
    assert np.array_equal(in_memory.observed.keys, streamed.observed.keys)
    assert len(in_memory) == len(streamed)


def test_parquet_len_matches_row_count(tmp_path: Path) -> None:
    df = _make_df(123)
    path = tmp_path / "interactions.parquet"
    df.to_parquet(path, index=False)

    source = ChunkedFileSource(
        path=path, format="parquet", user_col="user_id", item_col="item_id", chunk_size=10
    )
    assert len(source) == 123
