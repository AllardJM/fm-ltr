"""InMemorySource / Dataset: reproduces the original's `_init_interactions` index and
observed-items semantics, including the `fit_partial` quirk (training rows are
*replaced* each call, but the observed-items exclusion set is *extended*)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rankfm_torch.data.in_memory import InMemorySource
from rankfm_torch.dataset import Dataset


def test_build_sorted_unique_index_and_shapes() -> None:
    df = pd.DataFrame(
        [(3, 30), (1, 10), (2, 20), (1, 30)], columns=["user_id", "item_id"]
    )
    dataset = Dataset.build(InMemorySource.from_interactions(df))

    assert list(dataset.user_index.ids) == [1, 2, 3]
    assert list(dataset.item_index.ids) == [10, 20, 30]
    assert len(dataset) == 4
    assert dataset.sample_weight.shape == (4,)
    assert np.all(dataset.sample_weight == 1.0)


def test_build_default_sample_weight_is_ones() -> None:
    df = pd.DataFrame([(1, 1), (1, 2)], columns=["user_id", "item_id"])
    dataset = Dataset.build(InMemorySource.from_interactions(df))
    assert np.array_equal(dataset.sample_weight, np.array([1.0, 1.0], dtype=np.float32))


def test_build_custom_sample_weight() -> None:
    df = pd.DataFrame([(1, 1), (1, 2)], columns=["user_id", "item_id"])
    sw = np.array([0.5, 2.0])
    dataset = Dataset.build(InMemorySource.from_interactions(df, sample_weight=sw))
    assert np.array_equal(dataset.sample_weight, np.array([0.5, 2.0], dtype=np.float32))


def test_observed_items_matches_all_training_pairs() -> None:
    df = pd.DataFrame(
        [(1, 1), (1, 3), (2, 1), (2, 2)], columns=["user_id", "item_id"]
    )
    dataset = Dataset.build(InMemorySource.from_interactions(df))

    u1 = dataset.user_index.get_index(1)
    u2 = dataset.user_index.get_index(2)
    i1 = dataset.item_index.get_index(1)
    i2 = dataset.item_index.get_index(2)
    i3 = dataset.item_index.get_index(3)

    assert dataset.observed.is_observed(np.array([u1]), np.array([i1]))[0]
    assert dataset.observed.is_observed(np.array([u1]), np.array([i3]))[0]
    assert not dataset.observed.is_observed(np.array([u1]), np.array([i2]))[0]
    assert dataset.observed.is_observed(np.array([u2]), np.array([i2]))[0]

    user_items = dataset.observed.user_items()
    assert sorted(user_items[u1].tolist()) == sorted([i1, i3])
    assert sorted(user_items[u2].tolist()) == sorted([i1, i2])


def test_extend_replaces_training_rows_but_unions_observed_items() -> None:
    """The key `fit_partial` quirk (rankfm.py:150-176): the new batch REPLACES
    the training arrays, while observed-items are UNIONED, not replaced."""
    initial = pd.DataFrame([(1, 1), (1, 2), (2, 1)], columns=["user_id", "item_id"])
    dataset = Dataset.build(InMemorySource.from_interactions(initial))

    # (2, 2) uses only already-known ids, but is a new pair for user 2
    new_batch = pd.DataFrame([(2, 2)], columns=["user_id", "item_id"])
    extended = dataset.extend(InMemorySource.from_interactions(new_batch))

    # training rows: only the new batch, not the accumulated history
    assert len(extended) == 1

    u2 = extended.user_index.get_index(2)
    i1 = extended.item_index.get_index(1)
    i2 = extended.item_index.get_index(2)

    # observed items: union of old ({1}) + new ({2}) for user 2
    user_items = extended.observed.user_items()
    assert sorted(user_items[u2].tolist()) == sorted([i1, i2])


def test_extend_does_not_grow_id_index() -> None:
    """`fit_partial` does not accept new user/item ids -- unknown ids are dropped."""
    initial = pd.DataFrame([(1, 1), (2, 2)], columns=["user_id", "item_id"])
    dataset = Dataset.build(InMemorySource.from_interactions(initial))

    new_batch = pd.DataFrame([(1, 2), (99, 99)], columns=["user_id", "item_id"])
    extended = dataset.extend(InMemorySource.from_interactions(new_batch))

    assert list(extended.user_index.ids) == [1, 2]
    assert list(extended.item_index.ids) == [1, 2]
    # only the (1, 2) row survives; (99, 99) is dropped as unknown
    assert len(extended) == 1


def test_iter_chunks_matches_single_chunk() -> None:
    df = pd.DataFrame(
        [(i, i * 2) for i in range(10)], columns=["user_id", "item_id"]
    )
    source = InMemorySource.from_interactions(df)
    full = list(source.iter_chunks())
    assert len(full) == 1
    assert len(full[0]) == 10

    chunked = list(source.iter_chunks(chunk_size=3))
    assert len(chunked) == 4
    assert sum(len(c) for c in chunked) == 10
