"""score()/recommend() shape/dtype/cold-start behavior, mirroring the original's
`test__predict__*` and `test__recommend__*` tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
from helpers import pair_scores

from rankfm_torch import items_by_user
from rankfm_torch.rankfm import RankFM


def test_predict_good_train_shape_no_missing(sample_data: dict[str, object]) -> None:
    model = RankFM(factors=2)
    model.fit(sample_data["intx_train_pd_int"])
    scores = pair_scores(model, sample_data["intx_train_pd_int"])

    assert scores.shape == (9,)
    assert scores.dtype == np.float32
    assert np.sum(np.isnan(scores)) == 0


def test_predict_disjoint_cold_start_nan(sample_data: dict[str, object]) -> None:
    model = RankFM(factors=2)
    model.fit(sample_data["intx_train_pd_int"])
    scores = pair_scores(model, sample_data["intx_valid_disjoint"], cold_start="nan")

    assert scores.shape == (9,)
    assert np.sum(np.isnan(scores)) == 4


def test_predict_disjoint_cold_start_drop(sample_data: dict[str, object]) -> None:
    model = RankFM(factors=2)
    model.fit(sample_data["intx_train_pd_int"])
    scored = model.score(items_by_user(sample_data["intx_valid_disjoint"]), cold_start="drop")

    assert len(scored) == 5
    assert scored["score"].notna().all() and scored["rank"].notna().all()


def test_recommend_train_users(sample_data: dict[str, object]) -> None:
    model = RankFM(factors=2)
    model.fit(sample_data["intx_train_pd_int"])
    recs = model.recommend(sample_data["train_users"], n_items=3)

    assert isinstance(recs, pd.DataFrame)
    assert recs.shape == (3, 3)
    assert np.array_equal(recs.index.values, sample_data["train_users"])
    assert recs.isin(sample_data["intx_train_pd_int"]["item_id"].values).all().all()


def test_recommend_train_users_without_their_training_items(sample_data: dict[str, object]) -> None:
    model = RankFM(factors=2)
    model.fit(sample_data["intx_train_pd_int"])
    recs = model.recommend(items_by_user(sample_data["intx_train_pd_int"]), n_items=3)

    assert recs.shape == (3, 3)
    recs_long = recs.stack().reset_index().drop("level_1", axis=1)
    recs_long.columns = ["user_id", "item_id"]
    overlap = pd.merge(
        sample_data["intx_train_pd_int"], recs_long, on=["user_id", "item_id"], how="inner"
    )
    assert overlap.empty


def test_recommend_valid_users_cold_start_nan(sample_data: dict[str, object]) -> None:
    model = RankFM(factors=2)
    model.fit(sample_data["intx_train_pd_int"])
    recs = model.recommend(sample_data["valid_users"], n_items=3, cold_start="nan")

    assert recs.shape == (4, 3)
    assert sorted(recs.index.values) == sorted(sample_data["valid_users"])
    new_users = list(set(sample_data["valid_users"]) - set(sample_data["train_users"]))
    assert recs.loc[new_users].isnull().all().all()


def test_recommend_valid_users_cold_start_drop(sample_data: dict[str, object]) -> None:
    model = RankFM(factors=2)
    model.fit(sample_data["intx_train_pd_int"])
    recs = model.recommend(sample_data["valid_users"], n_items=3, cold_start="drop")

    assert recs.shape == (2, 3)
    same_users = list(set(sample_data["valid_users"]) & set(sample_data["train_users"]))
    assert sorted(same_users) == sorted(recs.index.values)
