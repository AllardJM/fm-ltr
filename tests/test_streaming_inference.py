"""Out-of-core (streaming) inference: recommend/score user chunking and
optional sharded-parquet output (Phase F)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rankfm_torch.rankfm import RankFM


@pytest.fixture
def fitted() -> RankFM:
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {"user_id": rng.integers(0, 50, 1200), "item_id": rng.integers(0, 30, 1200)}
    ).drop_duplicates()
    return RankFM(factors=8, loss="bpr", seed=0).fit(df, epochs=3)


def _row_values(series: pd.Series) -> list[object]:
    return [v for v in series.tolist() if not (isinstance(v, float) and np.isnan(v))]


def test_chunked_recommend_equals_unchunked(fitted: RankFM) -> None:
    users = list(range(50))
    assert fitted.recommend(users, n_items=5).equals(
        fitted.recommend(users, n_items=5, user_batch_size=7)
    )


def test_generator_users_input(fitted: RankFM) -> None:
    users = list(range(50))
    full = fitted.recommend(users, n_items=5)
    streamed = fitted.recommend((u for u in users), n_items=5, user_batch_size=8)
    assert streamed.equals(full)


def test_exclude_items_honored_per_chunk(fitted: RankFM) -> None:
    users = list(range(50))
    excl = [[0, 1] if u % 2 == 0 else [] for u in users]
    table = pd.DataFrame({"user_id": users, "items": excl})
    recs = fitted.recommend(table, n_items=5, user_batch_size=6)
    for u in users:
        if u % 2 == 0:
            row = _row_values(recs.loc[u])
            assert 0 not in row and 1 not in row


def test_recommend_writes_sharded_parquet(tmp_path: Path, fitted: RankFM) -> None:
    users = list(range(50))
    ret = fitted.recommend(users, n_items=5, user_batch_size=9, output_path=tmp_path / "recs")
    assert isinstance(ret, Path)

    shards = sorted((tmp_path / "recs").glob("*.parquet"))
    assert len(shards) == 6  # ceil(50 / 9)
    combined = pd.concat([pd.read_parquet(s) for s in shards])
    assert len(combined) == 50
    assert "user_id" in combined.columns and "rec_0" in combined.columns


def test_chunked_score_equals_unchunked(fitted: RankFM) -> None:
    data = pd.DataFrame(
        {"user_id": [0, 1, 2, 3, 4, 99], "items": [[0, 5], [1], [2, 3, 4], [3], [4, 0], [0]]}
    )
    pd.testing.assert_frame_equal(fitted.score(data), fitted.score(data, user_batch_size=2))


def test_score_writes_sharded_parquet_with_drop(tmp_path: Path, fitted: RankFM) -> None:
    data = pd.DataFrame(
        {"user_id": [0, 1, 2, 3, 4, 99], "items": [[0], [1], [2], [3], [4], [0]]}
    )
    ret = fitted.score(
        data, user_batch_size=2, output_path=tmp_path / "scores", cold_start="drop"
    )
    assert isinstance(ret, Path)

    scores = pd.concat(
        [pd.read_parquet(s) for s in sorted((tmp_path / "scores").glob("*.parquet"))]
    )
    assert len(scores) == 5  # the unknown user (99) row is dropped
    assert set(scores.columns) == {"user_id", "item_id", "score", "rank"}
