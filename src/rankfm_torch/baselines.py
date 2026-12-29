"""Non-personalized baselines to measure a fitted `RankFM` against.

A personalized model that only matches "recommend everyone the most popular
items" has learned item popularity and little else, so this is the first
number to check a model's ranking metrics against. :class:`MostPopular`
exposes the same ``recommend()`` and ``score()`` inputs and outputs as
:class:`rankfm_torch.rankfm.RankFM`, so it drops straight into
:mod:`rankfm_torch.evaluation`.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd

from rankfm_torch.data.in_memory import get_data
from rankfm_torch.inputs import explode_lists, split_user_table

ColdStart = Literal["nan", "drop"]


class MostPopular:
    """Recommends the same most-popular items to every user.

    Popularity is the number of *distinct users* who interacted with an item,
    so repeated rows for the same ``(user, item)`` pair don't inflate it. If
    `sample_weight` is given to `fit`, popularity is the sum of those weights
    per item instead. Ties are broken by item id, ascending, so the ranking is
    deterministic.

    Unlike a fitted `RankFM`, there is no cold-start problem: a user never seen
    in `fit` still gets the popular list.
    """

    def __init__(self) -> None:
        self.is_fit = False
        self.popularity: pd.Series = pd.Series(dtype="float64")
        self._ranked: np.ndarray = np.empty(0, dtype=object)

    def fit(self, interactions: Any, sample_weight: Any | None = None) -> MostPopular:
        """Rank items by popularity in `interactions` (``[user_id, item_id]``, any column names).

        :param sample_weight: optional per-row weights, aligned with
            `interactions`; when given, an item's popularity is the sum of its
            rows' weights rather than its number of distinct users.
        """
        data = get_data(interactions)
        if data.ndim != 2 or data.shape[1] != 2:
            raise AssertionError("[interactions] should be: [user_id, item_id]")
        frame = pd.DataFrame({"user_id": data[:, 0], "item_id": data[:, 1]})
        pairs = frame.drop_duplicates(ignore_index=True)

        if sample_weight is None:
            popularity = pairs.groupby("item_id", sort=True).size().astype("float64")
        else:
            weights = get_data(sample_weight).astype("float64").reshape(-1)
            if len(weights) != len(frame):
                raise AssertionError("[sample_weight] must have the same length as [interactions]")
            popularity = frame.assign(weight=weights).groupby("item_id", sort=True)["weight"].sum()

        # groupby sorted by item id; a stable sort on the score keeps that order within ties
        self.popularity = popularity.sort_values(ascending=False, kind="stable")
        self._ranked = self.popularity.index.to_numpy()
        self.is_fit = True
        return self

    @property
    def item_id(self) -> pd.Series:
        """Sorted unique item identifiers seen in `fit` (matches `RankFM.item_id`)."""
        return pd.Series(np.sort(self._ranked))

    def top_items(self, n_items: int = 10) -> np.ndarray:
        """The `n_items` most popular item ids, most popular first."""
        self._require_fit()
        return self._ranked[:n_items].copy()

    def recommend(
        self,
        users: Any,
        n_items: int = 10,
        cold_start: ColdStart = "nan",
        user_batch_size: int | None = None,
    ) -> pd.DataFrame:
        """Top-N most popular items for each user, in the same layout `RankFM.recommend` returns.

        :param users: user ids alone, or a table whose first column is the user
            id and whose second column holds a list of item ids to leave out for
            that user -- the same input `RankFM.recommend` takes. Skipped items
            are replaced from further down the popularity ranking.
        :param cold_start: what to do with a user for whom fewer than `n_items`
            items remain: ``"nan"`` pads the row with NaN, ``"drop"`` removes
            the row (the same rule `RankFM.recommend` applies). Users unseen in
            `fit` are not cold here; they get the popular list like anyone else.
        :param user_batch_size: accepted so calls written for
            `RankFM.recommend` work unchanged; this baseline needs no batching.
        """
        self._require_fit()
        if cold_start not in ("nan", "drop"):
            raise ValueError("param [cold_start] must be set to either 'nan' or 'drop'")

        users_arr, lists = split_user_table(users)
        n_ranked = len(self._ranked)
        k = min(n_items, n_ranked)
        result = np.full((len(users_arr), n_items), np.nan, dtype=object)
        result[:, :k] = self._ranked[:k]

        if lists is not None and len(users_arr):
            rows, items = explode_lists(lists)
            # position of each excluded item in the popularity ranking (-1: unknown item)
            rank_pos = self.popularity.index.get_indexer(items)  # type: ignore[arg-type]
            keep = rank_pos >= 0
            rows, rank_pos = rows[keep], rank_pos[keep]
            # group each user's excluded positions together (one sort, then one slice per user)
            order = np.lexsort((rank_pos, rows))
            rows, rank_pos = rows[order], rank_pos[order]
            is_start = np.ones(len(rows), dtype=bool)
            is_start[1:] = rows[1:] != rows[:-1]
            starts = np.flatnonzero(is_start)
            ends = np.append(starts[1:], len(rows))
            for start, end in zip(starts, ends, strict=True):
                excluded = rank_pos[start:end]
                # skipping m items can push the top n at most m places down the ranking
                window = self._ranked[: n_items + len(excluded)]
                allowed = np.ones(len(window), dtype=bool)
                allowed[excluded[excluded < len(window)]] = False
                selected = window[allowed][:n_items]
                row = rows[start]
                result[row] = np.nan
                result[row, : len(selected)] = selected

        recs = pd.DataFrame(result, index=pd.Index(users_arr))
        return recs if cold_start == "nan" else recs.dropna(how="any")

    def score(self, data: Any, cold_start: ColdStart = "nan") -> pd.DataFrame:
        """Rank a given list of items for each user by popularity.

        Same input and output as `RankFM.score`: `data` has the user id in its
        first column and a list of items in its second; the result has columns
        ``user_id``, ``item_id``, ``score`` (the item's popularity) and
        ``rank``. An item unseen in `fit` has no score: ``NaN`` with
        ``cold_start="nan"``, removed with ``"drop"``.
        """
        self._require_fit()
        if cold_start not in ("nan", "drop"):
            raise ValueError("param [cold_start] must be set to either 'nan' or 'drop'")
        users_arr, lists = split_user_table(data)
        if lists is None:
            raise ValueError(
                "[data] needs a second column holding the list of items to rank for each user"
            )
        rows, items = explode_lists(lists)
        rank_pos = self.popularity.index.get_indexer(items)  # type: ignore[arg-type]
        valid = rank_pos >= 0
        # the ranking is already best-first with ties settled, so its position orders the items
        order = np.lexsort((np.where(valid, rank_pos, len(self._ranked)), rows))
        rows, items, rank_pos, valid = rows[order], items[order], rank_pos[order], valid[order]
        position = np.arange(len(rows))
        starts = np.r_[True, rows[1:] != rows[:-1]] if len(rows) else np.empty(0, dtype=bool)
        rank = position - np.maximum.accumulate(np.where(starts, position, 0)) + 1

        scores = np.full(len(rows), np.nan, dtype=np.float32)
        scores[valid] = self.popularity.to_numpy()[rank_pos[valid]]
        frame = pd.DataFrame(
            {
                "user_id": users_arr[rows],
                "item_id": items,
                "score": scores,
                "rank": pd.array(rank, dtype="Int64"),
            }
        )
        frame.loc[~valid, "rank"] = pd.NA
        return frame[valid].reset_index(drop=True) if cold_start == "drop" else frame

    def _require_fit(self) -> None:
        if not self.is_fit:
            raise RuntimeError("you must fit the baseline before asking it for recommendations")


def most_popular_items(
    interactions: Any, n_items: int = 10, sample_weight: Any | None = None
) -> np.ndarray:
    """The `n_items` most popular item ids in `interactions`, most popular first.

    A one-call shortcut for ``MostPopular().fit(interactions).top_items(n_items)``;
    see :class:`MostPopular` for how popularity is defined. Use the class when
    you want per-user lists (`recommend`) or to pass the baseline to the
    metrics in :mod:`rankfm_torch.evaluation`.
    """
    return MostPopular().fit(interactions, sample_weight).top_items(n_items)
