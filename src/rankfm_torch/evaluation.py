"""Model evaluation/ranking metrics for out-of-sample validation.

Ported from the original ``rankfm.evaluation`` module with equivalent
semantics, operating against any object exposing ``.is_fit``, ``.recommend()``
and (for `diversity` only) ``.item_id`` -- matching :class:`rankfm_torch.rankfm.RankFM`.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import pandas as pd


class RecommenderLike(Protocol):
    """Structural interface required by the metrics in this module."""

    is_fit: bool

    def recommend(
        self, users: Any, n_items: int, filter_previous: bool, cold_start: str
    ) -> pd.DataFrame: ...


def _get_data(obj: Any) -> np.ndarray:
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        return obj.to_numpy()
    if isinstance(obj, np.ndarray):
        return obj
    raise TypeError("input data must be a pd.DataFrame/pd.Series or np.ndarray")


def _test_user_items(test_interactions: Any) -> dict[Any, set[Any]]:
    df = pd.DataFrame(_get_data(test_interactions), columns=["user_id", "item_id"])
    return df.groupby("user_id")["item_id"].apply(set).to_dict()


def _test_recs(
    model: RecommenderLike, test_user_items: dict[Any, set[Any]], k: int, filter_previous: bool
) -> pd.DataFrame:
    test_users = list(test_user_items.keys())
    return model.recommend(
        users=test_users, n_items=k, filter_previous=filter_previous, cold_start="drop"
    )


def hit_rate(
    model: RecommenderLike, test_interactions: Any, k: int = 10, filter_previous: bool = False
) -> float:
    """Proportion of test users with at least one relevant recommended item."""
    assert model.is_fit, "you must fit the model prior to evaluating hold-out metrics"

    test_user_items = _test_user_items(test_interactions)
    test_recs = _test_recs(model, test_user_items, k, filter_previous)
    comm_user = test_recs.index.values

    return float(
        np.mean(
            [int(len(set(test_recs.loc[u]) & test_user_items[u]) > 0) for u in comm_user]
        )
    )


def reciprocal_rank(
    model: RecommenderLike, test_interactions: Any, k: int = 10, filter_previous: bool = False
) -> float:
    """Mean reciprocal rank of the first relevant recommended item."""
    assert model.is_fit, "you must fit the model prior to evaluating hold-out metrics"

    test_user_items = _test_user_items(test_interactions)
    test_recs = _test_recs(model, test_user_items, k, filter_previous)
    comm_user = test_recs.index.values

    match_indexes = [
        np.where(test_recs.loc[u].isin(set(test_recs.loc[u]) & test_user_items[u]))[0]
        for u in comm_user
    ]
    return float(
        np.mean([1 / (np.min(idx) + 1) if len(idx) > 0 else 0 for idx in match_indexes])
    )


def discounted_cumulative_gain(
    model: RecommenderLike, test_interactions: Any, k: int = 10, filter_previous: bool = False
) -> float:
    """Mean discounted cumulative gain of relevant recommended items."""
    assert model.is_fit, "you must fit the model prior to evaluating hold-out metrics"

    test_user_items = _test_user_items(test_interactions)
    test_recs = _test_recs(model, test_user_items, k, filter_previous)
    comm_user = test_recs.index.values

    match_indexes = [
        np.where(test_recs.loc[u].isin(set(test_recs.loc[u]) & test_user_items[u]))[0]
        for u in comm_user
    ]
    return float(
        np.mean(
            [np.sum(1 / np.log2(idx + 2)) if len(idx) > 0 else 0 for idx in match_indexes]
        )
    )


def precision(
    model: RecommenderLike, test_interactions: Any, k: int = 10, filter_previous: bool = False
) -> float:
    """Mean precision (relevant / recommended) across test users."""
    assert model.is_fit, "you must fit the model prior to evaluating hold-out metrics"

    test_user_items = _test_user_items(test_interactions)
    test_recs = _test_recs(model, test_user_items, k, filter_previous)
    comm_user = test_recs.index.values

    return float(
        np.mean(
            [
                len(set(test_recs.loc[u]) & test_user_items[u]) / len(test_recs.loc[u])
                for u in comm_user
            ]
        )
    )


def recall(
    model: RecommenderLike, test_interactions: Any, k: int = 10, filter_previous: bool = False
) -> float:
    """Mean recall (relevant recommended / total relevant) across test users."""
    assert model.is_fit, "you must fit the model prior to evaluating hold-out metrics"

    test_user_items = _test_user_items(test_interactions)
    test_recs = _test_recs(model, test_user_items, k, filter_previous)
    comm_user = test_recs.index.values

    return float(
        np.mean(
            [
                len(set(test_recs.loc[u]) & test_user_items[u]) / len(test_user_items[u])
                for u in comm_user
            ]
        )
    )


def diversity(
    model: Any, test_interactions: Any, k: int = 10, filter_previous: bool = False
) -> pd.DataFrame:
    """Count/percentage of test users each item was recommended to."""
    assert model.is_fit, "you must fit the model prior to evaluating hold-out metrics"

    test_interactions_df = pd.DataFrame(
        _get_data(test_interactions), columns=["user_id", "item_id"]
    )
    test_users = test_interactions_df["user_id"].unique()
    test_recs = model.recommend(
        users=test_users, n_items=k, filter_previous=filter_previous, cold_start="drop"
    )
    comm_user = test_recs.index.values

    test_recs_long = test_recs.stack().reset_index().drop("level_1", axis=1)
    test_recs_long.columns = ["user_id", "item_id"]

    user_counts = test_recs_long.groupby("item_id")["user_id"].count().to_frame("cnt_users")
    user_counts = (
        user_counts.reindex(model.item_id.values, fill_value=0)
        .sort_values("cnt_users", ascending=False)
        .reset_index()
    )
    user_counts["pct_users"] = user_counts["cnt_users"] / len(comm_user)
    return pd.DataFrame(user_counts)
