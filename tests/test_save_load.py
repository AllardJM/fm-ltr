"""Slim-checkpoint save()/load() round-trip, flexible fit_partial feature updates,
and recommend()'s exclude_items filtering (Phases A-C)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from rankfm_torch.rankfm import _CHECKPOINT_VERSION, RankFM


def _toy() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    inter = pd.DataFrame(
        {"user_id": [1, 1, 2, 2, 3, 3, 4, 4], "item_id": [10, 11, 10, 12, 11, 12, 10, 13]}
    )
    uf = pd.DataFrame({"user_id": [1, 2, 3, 4], "age": [20, 30, 40, 50], "vip": [1, 0, 1, 0]})
    itf = pd.DataFrame({"item_id": [10, 11, 12, 13], "price": [1.0, 2.0, 3.0, 4.0]})
    return inter, uf, itf


def _row_values(series: pd.Series) -> list[object]:
    return [v for v in series.tolist() if not (isinstance(v, float) and np.isnan(v))]


def test_save_load_round_trip(tmp_path: Path) -> None:
    inter, uf, itf = _toy()
    model = RankFM(factors=4, loss="warp", seed=0)
    model.fit(inter, user_features=uf, item_features=itf, epochs=3)
    pairs = pd.DataFrame({"user_id": [1, 2, 3], "item_id": [10, 11, 12]})
    preds = model.predict(pairs)
    recs = model.recommend([1, 2, 3], n_items=3)

    path = tmp_path / "m.pt"
    model.save(path)
    reloaded = RankFM.load(path)

    assert np.allclose(preds, reloaded.predict(pairs), equal_nan=True)
    assert recs.equals(reloaded.recommend([1, 2, 3], n_items=3))
    assert reloaded.is_fit


def test_checkpoint_is_slim(tmp_path: Path) -> None:
    # a model fit on many interactions serializes small: no per-row arrays are kept
    rng = np.random.default_rng(0)
    big = pd.DataFrame(
        {"user_id": rng.integers(0, 50, 20_000), "item_id": rng.integers(0, 30, 20_000)}
    )
    model = RankFM(factors=4, seed=0).fit(big, epochs=1)
    path = tmp_path / "m.pt"
    model.save(path)
    # far below the raw interaction footprint (20000 * 2 * 8 bytes = 320 KB)
    assert path.stat().st_size < 50_000


def test_load_rejects_unknown_version(tmp_path: Path) -> None:
    inter, _, _ = _toy()
    model = RankFM(factors=4, seed=0).fit(inter, epochs=1)
    path = tmp_path / "m.pt"
    model.save(path)

    checkpoint = torch.load(path, weights_only=False)
    checkpoint["checkpoint_version"] = _CHECKPOINT_VERSION + 99
    torch.save(checkpoint, path)

    with pytest.raises(ValueError, match="unsupported checkpoint version"):
        RankFM.load(path)


def test_save_requires_fit(tmp_path: Path) -> None:
    model = RankFM(factors=4)
    with pytest.raises(RuntimeError):
        model.save(tmp_path / "unfit.pt")


def test_fit_partial_partial_feature_update_touches_only_supplied_rows() -> None:
    inter, uf, itf = _toy()
    model = RankFM(factors=4, seed=0).fit(inter, user_features=uf, item_features=itf, epochs=1)
    before = model.model.x_if.detach().cpu().numpy().copy()

    model.fit_partial(
        pd.DataFrame({"user_id": [1], "item_id": [13]}),
        item_features=pd.DataFrame({"item_id": [13], "price": [9.9]}),
        epochs=1,
    )
    after = model.model.x_if.detach().cpu().numpy()
    changed = np.where(~np.all(np.isclose(before, after), axis=1))[0]
    assert changed.tolist() == [model.dataset.item_index.get_index(13)]


def test_fit_partial_omitting_features_keeps_buffer() -> None:
    inter, uf, itf = _toy()
    model = RankFM(factors=4, seed=0).fit(inter, user_features=uf, item_features=itf, epochs=1)
    before = model.model.x_if.detach().cpu().numpy().copy()

    model.fit_partial(pd.DataFrame({"user_id": [1], "item_id": [10]}), epochs=1)
    assert np.allclose(before, model.model.x_if.detach().cpu().numpy())


def test_fit_partial_cannot_introduce_features_absent_at_first_fit() -> None:
    inter, uf, _ = _toy()
    model = RankFM(factors=4, seed=0).fit(inter, epochs=1)  # first fit had no features
    with pytest.raises(ValueError, match="can't be introduced"):
        model.fit_partial(
            pd.DataFrame({"user_id": [1], "item_id": [10]}), user_features=uf, epochs=1
        )


def test_exclude_items_removes_items() -> None:
    inter, _, _ = _toy()
    model = RankFM(factors=4, seed=0).fit(inter, epochs=2)
    recs = model.recommend([1, 2], n_items=4, exclude_items=[[10, 11], []])
    row1 = _row_values(recs.loc[1])
    assert 10 not in row1 and 11 not in row1


def test_exclude_items_none_and_nan_mean_no_exclusion() -> None:
    inter, _, _ = _toy()
    model = RankFM(factors=4, seed=0).fit(inter, epochs=2)
    # None and NaN entries must not raise and must leave those users unfiltered
    plain = model.recommend([1, 2], n_items=3)
    with_nulls = model.recommend([1, 2], n_items=3, exclude_items=[None, np.nan])
    assert plain.equals(with_nulls)


def test_exclude_items_length_mismatch_raises() -> None:
    inter, _, _ = _toy()
    model = RankFM(factors=4, seed=0).fit(inter, epochs=1)
    with pytest.raises(ValueError, match="aligned"):
        model.recommend([1, 2, 3], exclude_items=[[10]])
