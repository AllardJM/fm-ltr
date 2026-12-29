"""Public API error-path parity with the original's `test__fit__bad__*` tests,
plus the preserved `fit_partial` new-id-dropping quirk."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from helpers import pair_scores

from rankfm_torch.rankfm import RankFM


def test_fit_bad_rating_col_raises(sample_data: dict[str, object]) -> None:
    """More than 2 columns in interactions -- mirrors `test__fit__bad__rating_col`."""
    model = RankFM(factors=2)
    with pytest.raises(AssertionError):
        model.fit(sample_data["intx_train_pd_rating"])


def test_fit_bad_uf_no_id_raises_keyerror(sample_data: dict[str, object]) -> None:
    """mirrors `test__fit__bad__uf_no_id`."""
    model = RankFM(factors=2)
    with pytest.raises(KeyError):
        model.fit(sample_data["intx_train_pd_int"], user_features=sample_data["uf_no_id"])


def test_fit_bad_uf_str_cols_raises_valueerror(sample_data: dict[str, object]) -> None:
    """mirrors `test__fit__bad__uf_str_cols`."""
    model = RankFM(factors=2)
    with pytest.raises(ValueError):
        model.fit(sample_data["intx_train_pd_int"], user_features=sample_data["uf_str_cols"])


def test_fit_bad_if_no_id_raises_keyerror(sample_data: dict[str, object]) -> None:
    """mirrors `test__fit__bad__if_no_id`."""
    model = RankFM(factors=2)
    with pytest.raises(KeyError):
        model.fit(sample_data["intx_train_pd_int"], item_features=sample_data["if_no_id"])


def test_fit_bad_if_str_cols_raises_valueerror(sample_data: dict[str, object]) -> None:
    """mirrors `test__fit__bad__if_str_cols`."""
    model = RankFM(factors=2)
    with pytest.raises(ValueError):
        model.fit(sample_data["intx_train_pd_int"], item_features=sample_data["if_str_cols"])


@pytest.mark.parametrize(
    "interactions_key", ["intx_train_pd_int", "intx_train_pd_str", "intx_train_np"]
)
def test_fit_good_inputs(sample_data: dict[str, object], interactions_key: str) -> None:
    """mirrors `test__fit__good` -- int/str/ndarray interactions all fit successfully."""
    model = RankFM(factors=2)
    model.fit(sample_data[interactions_key], epochs=2, verbose=True)
    assert model.is_fit


def test_fit_good_with_features(sample_data: dict[str, object]) -> None:
    model = RankFM(factors=2)
    model.fit(
        sample_data["intx_train_pd_int"],
        user_features=sample_data["uf_pd_good"],
        item_features=sample_data["if_pd_good"],
        epochs=2,
    )
    assert model.is_fit


def test_fit_good_with_ndarray_features(sample_data: dict[str, object]) -> None:
    model = RankFM(factors=2)
    model.fit(
        sample_data["intx_train_pd_int"],
        user_features=sample_data["uf_np_good"],
        item_features=sample_data["if_np_good"],
        epochs=2,
    )
    assert model.is_fit


def test_fit_partial_drops_unknown_new_ids() -> None:
    """Preserved quirk: `fit_partial` on an already-fit model does not accept
    new user/item ids -- unknown ids are silently dropped, not added."""
    initial = pd.DataFrame([(1, 1), (2, 2)], columns=["user_id", "item_id"])
    model = RankFM(factors=2)
    model.fit(initial, epochs=1)

    known_user_count = len(model.user_id)
    known_item_count = len(model.item_id)

    new_batch = pd.DataFrame([(1, 2), (99, 99)], columns=["user_id", "item_id"])
    model.fit_partial(new_batch, epochs=1)

    assert len(model.user_id) == known_user_count
    assert len(model.item_id) == known_item_count

    # predicting on the never-seen (99, 99) pair should be NaN, not an error
    scores = pair_scores(model, pd.DataFrame([(99, 99)], columns=["user_id", "item_id"]))
    assert np.isnan(scores[0])


def test_config_validation_rejects_bad_loss() -> None:
    with pytest.raises(ValueError):
        RankFM(loss="not-a-real-loss")


def test_config_validation_rejects_bad_factors() -> None:
    with pytest.raises(ValueError):
        RankFM(factors=0)
