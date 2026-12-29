"""`recommend()` picks its top-N with a masked `topk`; these tests pin its output to a
plain per-user reference (sort every item, drop the excluded ones, take the first N)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from rankfm_torch import items_by_user
from rankfm_torch.rankfm import RankFM


@pytest.fixture
def interactions() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {"user_id": rng.integers(100, 160, 1200), "item_id": rng.integers(0, 40, 1200)}
    )
    return df.drop_duplicates().reset_index(drop=True)


@pytest.fixture
def model(interactions: pd.DataFrame) -> RankFM:
    fitted = RankFM(factors=6, seed=0)
    fitted.fit(interactions, epochs=3)
    return fitted


def _reference(
    model: RankFM,
    users: list[Any],
    n_items: int,
    excluded: dict[Any, set[Any]],
) -> pd.DataFrame:
    """Per-user: rank every item by score, skip that user's excluded ids, keep the first N."""
    assert model.model is not None and model.dataset is not None
    item_ids = model.dataset.item_index.ids
    out = np.full((len(users), n_items), np.nan, dtype=object)
    for row, user in enumerate(users):
        u_idx = model.dataset.user_index.to_index(np.array([user]))
        if np.isnan(u_idx[0]):
            continue
        with torch.no_grad():
            scores = model.model.all_item_scores(torch.tensor([int(u_idx[0])])).numpy()[0]
        ranked = [item_ids[i] for i in np.argsort(-scores, kind="stable")]
        kept = [item for item in ranked if item not in excluded.get(user, set())][:n_items]
        out[row, : len(kept)] = kept
    return pd.DataFrame(out, index=np.asarray(users))


def _seen(interactions: pd.DataFrame) -> dict[Any, set[Any]]:
    seen: dict[Any, set[Any]] = interactions.groupby("user_id")["item_id"].agg(set).to_dict()
    return seen


def _assert_same(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    assert actual.index.tolist() == expected.index.tolist()
    assert actual.shape == expected.shape
    a, e = actual.to_numpy(), expected.to_numpy()
    assert (pd.isna(a) == pd.isna(e)).all()
    assert (a[~pd.isna(a)] == e[~pd.isna(e)]).all()


def _table(users: list[Any], excluded: dict[Any, set[Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        {"user_id": users, "items": [sorted(excluded.get(u, set())) for u in users]}
    )


def test_plain_top_n_matches_reference(model: RankFM, interactions: pd.DataFrame) -> None:
    users = sorted(interactions["user_id"].unique().tolist())
    _assert_same(model.recommend(users, n_items=5), _reference(model, users, 5, {}))


def test_history_table_matches_reference(model: RankFM, interactions: pd.DataFrame) -> None:
    users = sorted(interactions["user_id"].unique().tolist())
    actual = model.recommend(items_by_user(interactions), n_items=5)
    _assert_same(actual, _reference(model, users, 5, _seen(interactions)))


def test_every_list_entry_shape_matches_reference(
    model: RankFM, interactions: pd.DataFrame
) -> None:
    users = sorted(interactions["user_id"].unique().tolist())[:20]
    # every entry shape the list column accepts: array, list, tuple, set, empty, None, NaN,
    # a single id, and a list holding an id the model doesn't know
    entries: list[Any] = [
        np.array([0, 1, 2]), [3, 4], (5, 6), {8, 9}, [], None, float("nan"), 7, [999_999, 5]
    ]
    exclude = [entries[i % len(entries)] for i in range(len(users))]
    excluded: dict[Any, set[Any]] = {}
    for user, entry in zip(users, exclude, strict=True):
        if entry is None or (isinstance(entry, float) and np.isnan(entry)):
            continue
        if isinstance(entry, (set, tuple, list)):
            excluded[user] = set(entry)
        else:
            excluded[user] = {entry} if np.isscalar(entry) else set(np.asarray(entry).tolist())

    actual = model.recommend(pd.DataFrame({"user_id": users, "items": exclude}), n_items=5)
    _assert_same(actual, _reference(model, users, 5, excluded))


def test_ndarray_table_input(model: RankFM, interactions: pd.DataFrame) -> None:
    users = sorted(interactions["user_id"].unique().tolist())[:6]
    table = np.empty((len(users), 2), dtype=object)
    table[:, 0] = users
    table[:, 1] = [[0, 1, 2, 3] for _ in users]
    excluded = {u: {0, 1, 2, 3} for u in users}
    _assert_same(model.recommend(table, n_items=5), _reference(model, users, 5, excluded))


def test_unknown_users_and_short_rows(model: RankFM, interactions: pd.DataFrame) -> None:
    known = sorted(interactions["user_id"].unique().tolist())[:4]
    users = [known[0], -1, known[1], -2, known[2], known[3]]
    seen = _seen(interactions)
    # asking for more items than exist leaves the tail NaN; unknown users are all NaN
    padded = model.recommend(_table(users, seen), n_items=60, cold_start="nan")
    _assert_same(padded, _reference(model, users, 60, seen))
    assert padded.loc[-1].isna().all()
    assert model.recommend(_table(users, seen), n_items=60, cold_start="drop").empty


def test_chunked_recommend_matches_unchunked(model: RankFM, interactions: pd.DataFrame) -> None:
    table = items_by_user(interactions)
    whole = model.recommend(table, n_items=5)
    chunked = model.recommend(table, n_items=5, user_batch_size=7)
    _assert_same(chunked, whole)


def test_generator_of_users(model: RankFM, interactions: pd.DataFrame) -> None:
    users = sorted(interactions["user_id"].unique().tolist())
    _assert_same(
        model.recommend((u for u in users), n_items=5, user_batch_size=9),
        model.recommend(users, n_items=5),
    )


def test_empty_user_list(model: RankFM) -> None:
    assert model.recommend([], n_items=5).empty
