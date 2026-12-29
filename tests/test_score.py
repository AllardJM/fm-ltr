"""`RankFM.score`: rank a caller-supplied list of items for each user."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from rankfm_torch import ChunkedFileSource, RankFM, items_by_user


@pytest.fixture
def interactions() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    df = pd.DataFrame(
        {"user_id": rng.integers(0, 40, 900), "item_id": rng.integers(100, 130, 900)}
    )
    return df.drop_duplicates().reset_index(drop=True)


@pytest.fixture
def model(interactions: pd.DataFrame) -> RankFM:
    return RankFM(factors=6, seed=0).fit(interactions, epochs=3)


def _direct(model: RankFM, user: int, item: int) -> float:
    assert model.model is not None and model.dataset is not None
    u = int(model.dataset.user_index.to_index(np.array([user]))[0])
    i = int(model.dataset.item_index.to_index(np.array([item]))[0])
    with torch.no_grad():
        return float(model.model.score_batch(torch.tensor([u]), torch.tensor([i]))[0])


def test_ranks_exactly_the_given_list(model: RankFM) -> None:
    data = pd.DataFrame({"user_id": [3, 7], "items": [[100, 105, 110, 129], [101, 102]]})
    out = model.score(data)

    assert out.columns.tolist() == ["user_id", "item_id", "score", "rank"]
    assert out["user_id"].tolist() == [3, 3, 3, 3, 7, 7]
    assert sorted(out.loc[out["user_id"] == 3, "item_id"].tolist()) == [100, 105, 110, 129]
    assert sorted(out.loc[out["user_id"] == 7, "item_id"].tolist()) == [101, 102]
    assert out.loc[out["user_id"] == 3, "rank"].tolist() == [1, 2, 3, 4]
    assert out.loc[out["user_id"] == 7, "rank"].tolist() == [1, 2]


def test_scores_match_the_model_and_order_descends(model: RankFM) -> None:
    data = pd.DataFrame({"user_id": [3], "items": [[100, 105, 110, 129, 117]]})
    out = model.score(data)

    for item, score in zip(out["item_id"], out["score"], strict=True):
        assert score == pytest.approx(_direct(model, 3, int(item)), rel=1e-5, abs=1e-6)
    assert out["score"].is_monotonic_decreasing


def test_input_order_of_users_is_kept(model: RankFM) -> None:
    data = pd.DataFrame({"user_id": [9, 2, 5], "items": [[100, 101], [100, 101], [100, 101]]})
    assert model.score(data)["user_id"].tolist() == [9, 9, 2, 2, 5, 5]


def test_unknown_user_and_item_are_nan_and_last(model: RankFM) -> None:
    data = pd.DataFrame({"user_id": [3, 999], "items": [[100, 555, 101], [100, 101]]})
    out = model.score(data)

    known = out[out["user_id"] == 3]
    assert known["item_id"].tolist()[-1] == 555
    assert np.isnan(known["score"].iloc[-1]) and pd.isna(known["rank"].iloc[-1])
    assert known["rank"].tolist()[:2] == [1, 2]

    unknown = out[out["user_id"] == 999]
    assert len(unknown) == 2 and unknown["score"].isna().all() and unknown["rank"].isna().all()


def test_cold_start_drop_removes_unscored_rows(model: RankFM) -> None:
    data = pd.DataFrame({"user_id": [3, 999], "items": [[100, 555, 101], [100, 101]]})
    out = model.score(data, cold_start="drop")
    assert out["user_id"].tolist() == [3, 3]
    assert out["score"].notna().all() and out["rank"].tolist() == [1, 2]


def test_empty_and_missing_lists_give_no_rows(model: RankFM) -> None:
    data = pd.DataFrame({"user_id": [3, 4, 5], "items": [[], None, [100]]})
    out = model.score(data)
    assert out["user_id"].tolist() == [5]


def test_list_column_is_required(model: RankFM) -> None:
    with pytest.raises(ValueError, match="list"):
        model.score([3, 4])
    with pytest.raises(ValueError, match="list"):
        model.score(pd.DataFrame({"user_id": [3, 4]}))


def test_bad_cold_start_raises(model: RankFM) -> None:
    with pytest.raises(ValueError, match="cold_start"):
        model.score(pd.DataFrame({"user_id": [3], "items": [[100]]}), cold_start="keep")


def test_unfit_model_raises() -> None:
    with pytest.raises(RuntimeError):
        RankFM().score(pd.DataFrame({"user_id": [3], "items": [[100]]}))


def test_batched_equals_single_call(model: RankFM, interactions: pd.DataFrame) -> None:
    data = items_by_user(interactions)
    whole = model.score(data)
    batched = model.score(data, user_batch_size=7)
    pd.testing.assert_frame_equal(whole, batched.reset_index(drop=True))


def test_writes_shards(tmp_path: Path, model: RankFM, interactions: pd.DataFrame) -> None:
    data = items_by_user(interactions)
    ret = model.score(data, user_batch_size=15, output_path=tmp_path / "scores")
    assert isinstance(ret, Path)

    shards = sorted((tmp_path / "scores").glob("*.parquet"))
    assert len(shards) == 3  # ceil(40 / 15)
    combined = pd.concat([pd.read_parquet(s) for s in shards])
    assert set(combined.columns) == {"user_id", "item_id", "score", "rank"}
    assert len(combined) == len(model.score(data))


def test_reloaded_model_scores_identically(
    tmp_path: Path, model: RankFM, interactions: pd.DataFrame
) -> None:
    data = items_by_user(interactions)
    model.save(tmp_path / "m.pt")
    reloaded = RankFM.load(tmp_path / "m.pt")

    pd.testing.assert_frame_equal(model.score(data), reloaded.score(data))
    exclude = items_by_user(interactions)
    assert model.recommend(exclude, n_items=5).equals(reloaded.recommend(exclude, n_items=5))


def test_streaming_fit_model_uses_the_same_inputs(
    tmp_path: Path, interactions: pd.DataFrame
) -> None:
    """A model fit from files has no stored history; exclusions work all the same."""
    path = tmp_path / "train.parquet"
    interactions.to_parquet(path)
    source = ChunkedFileSource(path, "parquet", user_col="user_id", item_col="item_id")
    streamed = RankFM(factors=6, seed=0).fit(source, epochs=2)

    history = items_by_user(interactions)
    recs = streamed.recommend(history, n_items=5)
    seen = dict(zip(history["user_id"], history["items"], strict=True))
    for user, row in recs.iterrows():
        assert not set(row.dropna().tolist()) & set(seen[user])

    out = streamed.score(history)
    assert len(out) == len(interactions) and out["score"].notna().all()
