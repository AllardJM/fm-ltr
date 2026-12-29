"""`items_by_user`: interaction rows -> the user + item-list table `score`/`recommend` take."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rankfm_torch import items_by_user


def test_one_row_per_user_with_distinct_items() -> None:
    rows = pd.DataFrame({"u": [2, 1, 2, 2, 1], "i": [7, 5, 8, 7, 5]})
    table = items_by_user(rows)

    assert table.columns.tolist() == ["u", "items"]
    assert table["u"].tolist() == [1, 2]
    assert table["items"].tolist() == [[5], [7, 8]]


def test_accepts_ndarray_and_string_ids() -> None:
    table = items_by_user(np.array([["X", "A"], ["X", "B"], ["Y", "A"]]))
    assert table.columns.tolist() == ["user_id", "items"]
    assert dict(zip(table["user_id"], table["items"], strict=True)) == {
        "X": ["A", "B"],
        "Y": ["A"],
    }


def test_extra_columns_are_ignored() -> None:
    rows = pd.DataFrame({"u": [1, 1], "i": [5, 6], "weight": [0.5, 2.0]})
    assert items_by_user(rows)["items"].tolist() == [[5, 6]]


def test_empty_input() -> None:
    table = items_by_user(pd.DataFrame({"u": [], "i": []}))
    assert len(table) == 0 and table.columns.tolist() == ["u", "items"]
