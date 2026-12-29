"""The one input format `score` and `recommend` take: a user and a list of items.

Both functions read a table whose first column is the user id and whose second
column holds a list of item ids for that user -- the items to rank (`score`) or
the items to leave out (`recommend`). Nothing here depends on how a model was
trained; the caller supplies the data, so in-memory, streaming and reloaded
models all behave the same.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def items_by_user(interactions: Any) -> pd.DataFrame:
    """Collapse ``[user_id, item_id]`` rows into one row per user with a list of items.

    This is how raw interactions become an input for `RankFM.recommend` (a
    user's purchase history, to leave out of the top k) or `RankFM.score` (a
    candidate set to rank).

    :param interactions: DataFrame or ndarray; the first column is the user id
        and the second the item id. Further columns are ignored.
    :return: DataFrame with the user column (keeping its name, or ``user_id``
        for an ndarray) and an ``items`` column of lists. Users are sorted, each
        list holds the user's distinct items in first-seen order.
    """
    if isinstance(interactions, pd.DataFrame):
        user_name = str(interactions.columns[0])
        users, items = interactions.iloc[:, 0].to_numpy(), interactions.iloc[:, 1].to_numpy()
    else:
        arr = np.asarray(interactions)
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError("[interactions] should be: [user_id, item_id]")
        user_name = "user_id"
        users, items = arr[:, 0], arr[:, 1]

    pairs = pd.DataFrame({user_name: users, "items": items}).drop_duplicates(ignore_index=True)
    if pairs.empty:
        return pd.DataFrame({user_name: users[:0], "items": pd.Series([], dtype=object)})
    return pairs.groupby(user_name, sort=True)["items"].agg(list).reset_index()


def split_user_table(data: Any) -> tuple[np.ndarray, pd.Series | None]:
    """Split a user table into ``(user ids, per-user item lists or None)``.

    Accepts a DataFrame (first column users, optional second column lists), a
    2-D ndarray laid out the same way, or anything one-dimensional (list,
    Series, 1-D array, generator) holding user ids only.
    """
    if isinstance(data, pd.DataFrame):
        users = data.iloc[:, 0].to_numpy()
        if data.shape[1] < 2:
            return users, None
        return users, pd.Series(data.iloc[:, 1].to_numpy(), dtype=object)
    if isinstance(data, np.ndarray) and data.ndim == 2:
        if data.shape[1] < 2:
            return data[:, 0], None
        return data[:, 0], pd.Series(list(data[:, 1]), dtype=object)
    if isinstance(data, pd.Series):
        return data.to_numpy(), None
    return np.asarray(list(data)), None


def explode_lists(lists: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Flatten per-user item lists into ``(row position, item id)`` arrays.

    Each entry may be a list, tuple, set, array or a single id. ``None``,
    ``NaN`` and empty entries contribute nothing.
    """
    exploded = pd.Series(lists.to_numpy(), dtype=object).explode()
    exploded = exploded[exploded.notna().to_numpy()]
    rows = exploded.index.to_numpy(dtype=np.int64)
    items = pd.Series(exploded.to_numpy()).infer_objects().to_numpy()
    return rows, items
