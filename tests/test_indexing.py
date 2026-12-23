"""IdIndex: sorted-unique id<->index mapping determinism, matching the original's
`pd.Series(np.sort(np.unique(ids)))` semantics."""

from __future__ import annotations

import numpy as np

from rankfm_torch.indexing import IdIndex


def test_from_ids_int_sorted_unique_order() -> None:
    # first-seen order is [3, 1, 2, 1] -- index assignment must follow sorted
    # *values*, not this order
    index = IdIndex.from_ids([3, 1, 2, 1])
    assert list(index.ids) == [1, 2, 3]
    assert index.get_index(1) == 0
    assert index.get_index(2) == 1
    assert index.get_index(3) == 2


def test_from_ids_str_sorted_unique_order() -> None:
    index = IdIndex.from_ids(["Z", "X", "Y", "X"])
    assert list(index.ids) == ["X", "Y", "Z"]


def test_to_index_round_trip() -> None:
    index = IdIndex.from_ids([10, 20, 30])
    mapped = index.to_index([30, 10, 20])
    assert np.array_equal(mapped, np.array([2.0, 0.0, 1.0]))
    ids = index.to_id(mapped)
    assert list(ids) == [30, 10, 20]


def test_to_index_unknown_id_is_nan() -> None:
    index = IdIndex.from_ids([1, 2, 3])
    mapped = index.to_index([1, 99, 3])
    assert mapped[0] == 0.0
    assert np.isnan(mapped[1])
    assert mapped[2] == 2.0


def test_to_id_with_nan_passthrough() -> None:
    index = IdIndex.from_ids([1, 2, 3])
    mapped = index.to_index([1, 99])
    ids = index.to_id(mapped)
    assert ids[0] == 1
    assert isinstance(ids[1], float) and np.isnan(ids[1])


def test_contains() -> None:
    index = IdIndex.from_ids([1, 2, 3])
    mask = index.contains([1, 5, 3])
    assert list(mask) == [True, False, True]


def test_union_extends_sorted() -> None:
    first = IdIndex.from_ids([1, 3, 5])
    combined = IdIndex.union(first, [3, 4, 6])
    assert list(combined.ids) == [1, 3, 4, 5, 6]


def test_len() -> None:
    index = IdIndex.from_ids([1, 2, 3, 3])
    assert len(index) == 3
