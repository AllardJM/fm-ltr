"""The most-popular-items baseline: ranking, exclusions, and use with the evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rankfm_torch import MostPopular, items_by_user, most_popular_items
from rankfm_torch.evaluation import hit_rate, precision


@pytest.fixture
def interactions() -> pd.DataFrame:
    # item popularity by distinct users: A=4, B=3, C=2, D=1, E=1
    rows = [
        ("u1", "A"), ("u1", "B"), ("u1", "C"),
        ("u2", "A"), ("u2", "B"),
        ("u3", "A"), ("u3", "B"), ("u3", "C"), ("u3", "D"),
        ("u4", "A"), ("u4", "E"),
    ]
    return pd.DataFrame(rows, columns=["user_id", "item_id"])


def test_most_popular_items_ranks_by_distinct_users(interactions: pd.DataFrame) -> None:
    assert most_popular_items(interactions, n_items=3).tolist() == ["A", "B", "C"]


def test_repeated_rows_do_not_inflate_popularity(interactions: pd.DataFrame) -> None:
    # u4 buying E ten more times is still one user
    extra = pd.DataFrame([("u4", "E")] * 10, columns=interactions.columns)
    repeated = pd.concat([interactions, extra])
    assert most_popular_items(repeated, n_items=3).tolist() == ["A", "B", "C"]


def test_ties_break_by_item_id(interactions: pd.DataFrame) -> None:
    assert most_popular_items(interactions, n_items=5).tolist() == ["A", "B", "C", "D", "E"]


def test_sample_weight_sums_weights_instead(interactions: pd.DataFrame) -> None:
    weight = np.where(interactions["item_id"] == "E", 100.0, 1.0)
    assert most_popular_items(interactions, n_items=2, sample_weight=weight).tolist() == ["E", "A"]


def test_n_items_larger_than_catalog_returns_everything(interactions: pd.DataFrame) -> None:
    assert len(most_popular_items(interactions, n_items=50)) == 5


def test_recommend_gives_every_user_the_same_list(interactions: pd.DataFrame) -> None:
    model = MostPopular().fit(interactions)
    recs = model.recommend(["u1", "u2", "brand-new"], n_items=2)

    assert model.is_fit
    assert recs.index.tolist() == ["u1", "u2", "brand-new"]
    assert recs.columns.tolist() == [0, 1]
    assert all(row == ["A", "B"] for row in recs.to_numpy().tolist())


def test_history_passed_with_users_is_skipped(interactions: pd.DataFrame) -> None:
    history = items_by_user(interactions)
    recs = MostPopular().fit(interactions).recommend(
        history[history["user_id"].isin(["u2", "u4"])], n_items=2
    )
    assert recs.loc["u2"].tolist() == ["C", "D"]
    assert recs.loc["u4"].tolist() == ["B", "C"]


def test_exclusions_are_per_user(interactions: pd.DataFrame) -> None:
    table = pd.DataFrame({"user_id": ["u1", "u2", "u3"], "items": [["A"], None, ["zzz"]]})
    recs = MostPopular().fit(interactions).recommend(table, n_items=2)
    assert recs.loc["u1"].tolist() == ["B", "C"]
    assert recs.loc["u2"].tolist() == ["A", "B"]
    assert recs.loc["u3"].tolist() == ["A", "B"]  # an unknown item id is ignored


def test_short_rows_are_nan_padded_or_dropped(interactions: pd.DataFrame) -> None:
    model = MostPopular().fit(interactions)
    history = items_by_user(interactions)
    table = history[history["user_id"].isin(["u3", "u2"])]
    # u3 already has A, B, C, D: only E is left
    padded = model.recommend(table, n_items=2, cold_start="nan")
    assert padded.loc["u3"].iloc[0] == "E"
    assert pd.isna(padded.loc["u3"].iloc[1])

    dropped = model.recommend(table, n_items=2, cold_start="drop")
    assert dropped.index.tolist() == ["u2"]


def test_score_ranks_the_given_list_by_popularity(interactions: pd.DataFrame) -> None:
    model = MostPopular().fit(interactions)
    data = pd.DataFrame({"user_id": ["u1", "new"], "items": [["D", "zzz", "A", "C"], ["E", "B"]]})
    out = model.score(data)

    assert out.columns.tolist() == ["user_id", "item_id", "score", "rank"]
    first = out[out["user_id"] == "u1"]
    assert first["item_id"].tolist() == ["A", "C", "D", "zzz"]
    assert first["score"].tolist()[:3] == [4.0, 2.0, 1.0]
    assert first["rank"].tolist()[:3] == [1, 2, 3] and pd.isna(first["rank"].iloc[3])
    assert out[out["user_id"] == "new"]["item_id"].tolist() == ["B", "E"]
    assert "zzz" not in model.score(data, cold_start="drop")["item_id"].tolist()


def test_metrics_take_an_exclusion_table(interactions: pd.DataFrame) -> None:
    model = MostPopular().fit(interactions)
    held_out = pd.DataFrame(
        [("u1", "D"), ("u2", "C"), ("u4", "A")], columns=["user_id", "item_id"]
    )
    # nothing left out: everyone gets [A, B], so only u4 hits
    assert hit_rate(model, held_out, k=2) == pytest.approx(1 / 3)
    # history left out: u1 gets [D, E] (hit), u2 [C, D] (hit), u4 [B, C] (miss)
    history = items_by_user(interactions)
    assert hit_rate(model, held_out, k=2, exclude=history) == pytest.approx(2 / 3)
    assert precision(model, held_out, k=2, exclude=history) == pytest.approx((0.5 + 0.5) / 3)


def test_recommend_before_fit_raises() -> None:
    with pytest.raises(RuntimeError, match="fit"):
        MostPopular().recommend(["u1"], n_items=2)


def test_item_id_lists_the_catalog(interactions: pd.DataFrame) -> None:
    assert MostPopular().fit(interactions).item_id.tolist() == ["A", "B", "C", "D", "E"]


def test_works_with_the_evaluation_metrics(interactions: pd.DataFrame) -> None:
    model = MostPopular().fit(interactions)
    held_out = pd.DataFrame(
        [("u1", "A"), ("u2", "E"), ("u4", "B")], columns=["user_id", "item_id"]
    )
    # top-2 is [A, B] for everyone: u1 and u4 hit, u2 misses
    assert hit_rate(model, held_out, k=2) == pytest.approx(2 / 3)
    assert precision(model, held_out, k=2) == pytest.approx((0.5 + 0.0 + 0.5) / 3)


def test_integer_ids_round_trip() -> None:
    df = pd.DataFrame({"user_id": [1, 1, 2, 3], "item_id": [10, 20, 10, 10]})
    recs = MostPopular().fit(df).recommend([1, 99], n_items=2)
    assert recs.loc[1].tolist() == [10, 20]
    assert recs.loc[99].tolist() == [10, 20]
