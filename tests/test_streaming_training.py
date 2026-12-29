"""Out-of-core (streaming) training via an on-disk ChunkedFileSource (Phase E)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from helpers import pair_scores

from rankfm_torch.data.streaming import ChunkedFileSource
from rankfm_torch.rankfm import RankFM


def _write_shards(df: pd.DataFrame, base: Path, n_shards: int, name: str = "train") -> Path:
    shard_dir = base / name
    shard_dir.mkdir()
    df = df.reset_index(drop=True)
    bounds = np.linspace(0, len(df), n_shards + 1, dtype=int)
    for k in range(n_shards):
        df.iloc[bounds[k] : bounds[k + 1]].to_parquet(shard_dir / f"shard_{k}.parquet", index=False)
    return shard_dir


def _source(shard_dir: Path, chunk_size: int = 200) -> ChunkedFileSource:
    return ChunkedFileSource(
        path=shard_dir,
        format="parquet",
        user_col="user_id",
        item_col="item_id",
        chunk_size=chunk_size,
    )


@pytest.fixture
def big_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {"user_id": rng.integers(0, 60, 1500), "item_id": rng.integers(0, 40, 1500)}
    )
    return df.drop_duplicates().reset_index(drop=True)


def test_streaming_fit_trains_over_shards(tmp_path: Path, big_df: pd.DataFrame) -> None:
    src = _source(_write_shards(big_df, tmp_path, 3))
    model = RankFM(
        factors=8,
        loss="warp",
        seed=0,
        batch_size=64,
        shuffle_buffer_size=500,
        stream_chunk_size=200,
    )
    model.fit(src, epochs=5)

    assert model.is_fit
    assert len(model.user_id) == big_df["user_id"].nunique()
    assert len(model.item_id) == big_df["item_id"].nunique()

    preds = pair_scores(model, pd.DataFrame({"user_id": [0, 1, 2], "item_id": [0, 1, 2]}))
    assert np.all(np.isfinite(preds))
    for _name, param in model.model.named_parameters():
        assert bool(np.isfinite(param.detach().cpu().numpy()).all())


def test_streaming_recommend_shape(tmp_path: Path, big_df: pd.DataFrame) -> None:
    src = _source(_write_shards(big_df, tmp_path, 2), chunk_size=300)
    model = RankFM(factors=8, loss="bpr", seed=0).fit(src, epochs=3)
    recs = model.recommend([0, 1, 2], n_items=5)
    assert recs.shape == (3, 5)


def test_streaming_partial_fit_same_ids(tmp_path: Path, big_df: pd.DataFrame) -> None:
    src = _source(_write_shards(big_df, tmp_path, 2), chunk_size=300)
    model = RankFM(factors=6, seed=0).fit(src, epochs=2)

    more = pd.DataFrame({"user_id": [0, 1, 2], "item_id": [0, 1, 2]})
    src2 = _source(_write_shards(more, tmp_path, 1, name="more"), chunk_size=100)
    model.fit_partial(src2, epochs=1)
    assert model.is_fit


def test_streaming_model_saves_and_reloads(tmp_path: Path, big_df: pd.DataFrame) -> None:
    src = _source(_write_shards(big_df, tmp_path, 3))
    model = RankFM(factors=6, seed=0).fit(src, epochs=2)
    pairs = pd.DataFrame({"user_id": [0, 1, 2], "item_id": [0, 1, 2]})

    path = tmp_path / "m.pt"
    model.save(path)
    reloaded = RankFM.load(path)
    assert np.allclose(pair_scores(model, pairs), pair_scores(reloaded, pairs), equal_nan=True)


def test_dataframe_input_keeps_in_memory_observed_set(big_df: pd.DataFrame) -> None:
    # a DataFrame fit builds the exact global observed set (for negative sampling);
    # the streaming path deliberately does not (index-only Dataset, per-batch exclusion)
    in_memory = RankFM(factors=6, seed=0).fit(big_df, epochs=1)
    assert len(in_memory.dataset.observed.keys) > 0
