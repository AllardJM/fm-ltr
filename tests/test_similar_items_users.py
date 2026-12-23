"""similar_items()/similar_users(), mirroring the original's
`test__similar_items__*`/`test__similar_users__*` tests."""

from __future__ import annotations

import numpy as np
import pytest

from rankfm_torch.rankfm import RankFM


def test_similar_items_good(sample_data: dict[str, object]) -> None:
    model = RankFM(factors=2)
    model.fit(sample_data["intx_train_pd_int"])
    similar = model.similar_items(1, n_items=3)

    assert similar.shape == (3,)
    assert np.isin(similar, sample_data["intx_train_pd_int"]["item_id"].unique()).all()
    assert 1 not in similar


def test_similar_items_unknown_id_raises() -> None:
    model = RankFM(factors=2)
    import pandas as pd

    model.fit(pd.DataFrame([(1, 1), (2, 2)], columns=["user_id", "item_id"]))
    with pytest.raises(AssertionError):
        model.similar_items(99, n_items=3)


def test_similar_users_good(sample_data: dict[str, object]) -> None:
    model = RankFM(factors=2)
    model.fit(sample_data["intx_train_pd_int"])
    similar = model.similar_users(1, n_users=2)

    assert similar.shape == (2,)
    assert np.isin(similar, sample_data["intx_train_pd_int"]["user_id"].unique()).all()
    assert 1 not in similar


def test_similar_users_unknown_id_raises() -> None:
    model = RankFM(factors=2)
    import pandas as pd

    model.fit(pd.DataFrame([(1, 1), (2, 2)], columns=["user_id", "item_id"]))
    with pytest.raises(AssertionError):
        model.similar_users(9, n_users=1)
