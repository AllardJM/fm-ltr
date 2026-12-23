"""FeatureTable validation/alignment: mirrors the original's `_init_features`
error paths (`test__fit__bad__uf_no_id`, `test__fit__bad__uf_str_cols`, etc.)."""

from __future__ import annotations

import numpy as np
import pytest

from rankfm_torch.features import FeatureTable
from rankfm_torch.indexing import IdIndex


def test_from_source_good_pd(sample_data: dict[str, object]) -> None:
    user_index = IdIndex.from_ids([1, 2, 3])
    table = FeatureTable.from_source(sample_data["uf_pd_good"], user_index, "user")
    assert table.values.shape == (3, 4)
    assert table.values.dtype == np.float32


def test_from_source_good_np(sample_data: dict[str, object]) -> None:
    user_index = IdIndex.from_ids([1, 2, 3])
    table = FeatureTable.from_source(sample_data["uf_np_good"], user_index, "user")
    assert table.values.shape == (3, 4)


def test_from_source_row_alignment() -> None:
    # deliberately out-of-order feature rows must be reordered to match the id index
    import pandas as pd

    user_index = IdIndex.from_ids([1, 2, 3])
    features = pd.DataFrame(
        [(3, 30.0), (1, 10.0), (2, 20.0)], columns=["user_id", "value"]
    )
    table = FeatureTable.from_source(features, user_index, "user")
    assert table.values[:, 0].tolist() == [10.0, 20.0, 30.0]


def test_from_source_missing_id_column_raises_keyerror(sample_data: dict[str, object]) -> None:
    user_index = IdIndex.from_ids([1, 2, 3])
    with pytest.raises(KeyError):
        FeatureTable.from_source(sample_data["uf_no_id"], user_index, "user")


def test_from_source_string_column_raises_valueerror(sample_data: dict[str, object]) -> None:
    user_index = IdIndex.from_ids([1, 2, 3])
    with pytest.raises(ValueError):
        FeatureTable.from_source(sample_data["uf_str_cols"], user_index, "user")


def test_from_source_item_missing_id_column_raises_keyerror(sample_data: dict[str, object]) -> None:
    item_index = IdIndex.from_ids([1, 2, 3, 4, 5, 6])
    with pytest.raises(KeyError):
        FeatureTable.from_source(sample_data["if_no_id"], item_index, "item")


def test_from_source_item_string_column_raises_valueerror(sample_data: dict[str, object]) -> None:
    item_index = IdIndex.from_ids([1, 2, 3, 4, 5, 6])
    with pytest.raises(ValueError):
        FeatureTable.from_source(sample_data["if_str_cols"], item_index, "item")


def test_from_source_extra_unknown_id_raises_keyerror() -> None:
    import pandas as pd

    user_index = IdIndex.from_ids([1, 2, 3])
    features = pd.DataFrame(
        [(1, 1.0), (2, 2.0), (3, 3.0), (4, 4.0)], columns=["user_id", "value"]
    )
    with pytest.raises(KeyError):
        FeatureTable.from_source(features, user_index, "user")


def test_empty_is_zeros_one_column() -> None:
    table = FeatureTable.empty(5)
    assert table.values.shape == (5, 1)
    assert np.all(table.values == 0.0)
