"""Cold-start scoring for brand-new users (never seen at fit time) who supply
side features at call time -- new capability beyond the original rankfm,
which has no such mechanism at all.

The core mathematical claim being tested: treating a cold-start user as
having `v_u = 0` and substituting into the full scoring equation is
*exactly* equivalent to `RankFMModule.score_cold_users`/`all_item_scores_cold`
(which drop the two terms that depend on `v_u`). See `docs/method.md`'s
"Scoring a brand-new user" section for the derivation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from rankfm_torch.features import parse_ad_hoc_features
from rankfm_torch.model import RankFMModule
from rankfm_torch.rankfm import RankFM


def _build_module(
    num_users: int, num_items: int, factors: int, num_user_features: int, num_item_features: int
) -> RankFMModule:
    rng = np.random.default_rng(0)
    x_uf = torch.from_numpy(rng.normal(size=(num_users, num_user_features)).astype(np.float32))
    x_if = torch.from_numpy(rng.normal(size=(num_items, num_item_features)).astype(np.float32))
    module = RankFMModule(
        num_users=num_users,
        num_items=num_items,
        factors=factors,
        sigma=0.1,
        alpha=0.01,
        beta=0.1,
        x_uf=x_uf,
        x_if=x_if,
        user_features_supplied=True,
        item_features_supplied=True,
    )
    with torch.no_grad():
        module.w_i.copy_(torch.from_numpy(rng.normal(size=num_items).astype(np.float32)))
        module.w_if.copy_(torch.from_numpy(rng.normal(size=num_item_features).astype(np.float32)))
        module.v_u.copy_(
            torch.from_numpy(rng.normal(size=(num_users, factors)).astype(np.float32))
        )
        module.v_i.copy_(
            torch.from_numpy(rng.normal(size=(num_items, factors)).astype(np.float32))
        )
        module.v_uf.copy_(
            torch.from_numpy(
                rng.normal(size=(num_user_features, factors)).astype(np.float32)
            )
        )
        module.v_if.copy_(
            torch.from_numpy(
                rng.normal(size=(num_item_features, factors)).astype(np.float32)
            )
        )
    return module


def test_score_cold_users_matches_zero_v_u_substitution() -> None:
    """score_cold_users(item, x_uf_new) must equal score_batch for a fake user
    appended with v_u=0 and x_uf=x_uf_new -- the exact algebraic claim."""
    module = _build_module(
        num_users=6, num_items=8, factors=4, num_user_features=3, num_item_features=2
    )

    rng = np.random.default_rng(1)
    x_uf_new = torch.from_numpy(rng.normal(size=(5, 3)).astype(np.float32))
    item_idx = torch.from_numpy(rng.integers(0, 8, size=5))

    cold_scores = module.score_cold_users(item_idx, x_uf_new)

    # append 5 fake users, each with v_u=0 and one row of x_uf_new, then use
    # the ordinary score_batch equation directly -- must match exactly
    reference_scores = torch.empty(5)
    for k in range(5):
        v_u = torch.zeros(module.factors)  # the "v_u=0" substitution being tested
        v_i = module.v_i[item_idx[k]]
        x_uf_row = x_uf_new[k]
        x_if_row = module.x_if[item_idx[k]]

        term1 = module.w_i[item_idx[k]]
        term2 = (v_u * v_i).sum(-1)
        term3 = (x_uf_row @ module.v_uf * v_i).sum(-1)
        term4 = x_if_row @ module.w_if
        term5 = ((x_if_row @ module.v_if) * v_u).sum(-1)
        reference_scores[k] = term1 + term2 + term3 + term4 + term5

    np.testing.assert_allclose(
        cold_scores.detach().numpy(), reference_scores.detach().numpy(), rtol=1e-5, atol=1e-5
    )


def test_all_item_scores_cold_matches_score_cold_users() -> None:
    module = _build_module(
        num_users=4, num_items=6, factors=3, num_user_features=2, num_item_features=2
    )
    rng = np.random.default_rng(2)
    x_uf_new = torch.from_numpy(rng.normal(size=(3, 2)).astype(np.float32))

    with torch.no_grad():
        dense = module.all_item_scores_cold(x_uf_new)  # (3, 6)

    for row in range(3):
        item_idx = torch.arange(6)
        expanded = x_uf_new[row].unsqueeze(0).expand(6, -1)
        with torch.no_grad():
            per_item = module.score_cold_users(item_idx, expanded)
        np.testing.assert_allclose(dense[row].numpy(), per_item.numpy(), rtol=1e-5, atol=1e-5)


def test_cold_scores_reduce_to_item_popularity_when_no_features() -> None:
    """If x_uf_new is all zeros too, the score should reduce to w_i + item-feature bias."""
    module = _build_module(
        num_users=4, num_items=5, factors=3, num_user_features=2, num_item_features=2
    )
    item_idx = torch.arange(5)
    x_uf_zero = torch.zeros(5, 2)

    with torch.no_grad():
        cold_scores = module.score_cold_users(item_idx, x_uf_zero)
        expected = module.w_i + module.x_if @ module.w_if

    np.testing.assert_allclose(cold_scores.numpy(), expected.numpy(), rtol=1e-5, atol=1e-5)


# ----------------------------------------------------------------------------
# parse_ad_hoc_features
# ----------------------------------------------------------------------------


def test_parse_ad_hoc_features_good() -> None:
    df = pd.DataFrame({"user_id": [10, 20], "f1": [1.0, 2.0], "f2": [3.0, 4.0]})
    result = parse_ad_hoc_features(df, expected_num_features=2, entity_name="user")
    assert set(result.keys()) == {10, 20}
    np.testing.assert_allclose(result[10], [1.0, 3.0])
    np.testing.assert_allclose(result[20], [2.0, 4.0])


def test_parse_ad_hoc_features_wrong_column_count_raises() -> None:
    df = pd.DataFrame({"user_id": [10], "f1": [1.0]})
    with pytest.raises(ValueError):
        parse_ad_hoc_features(df, expected_num_features=2, entity_name="user")


def test_parse_ad_hoc_features_duplicate_id_raises() -> None:
    df = pd.DataFrame({"user_id": [10, 10], "f1": [1.0, 2.0]})
    with pytest.raises(ValueError):
        parse_ad_hoc_features(df, expected_num_features=1, entity_name="user")


def test_parse_ad_hoc_features_non_numeric_raises() -> None:
    df = pd.DataFrame({"user_id": [10], "f1": ["a"]})
    with pytest.raises(ValueError):
        parse_ad_hoc_features(df, expected_num_features=1, entity_name="user")


# ----------------------------------------------------------------------------
# RankFM.predict / RankFM.recommend end to end
# ----------------------------------------------------------------------------


@pytest.fixture
def fitted_model_with_user_features() -> tuple[RankFM, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(3)
    num_users, num_items = 15, 12
    rows = []
    for u in range(num_users):
        n = rng.integers(3, 7)
        for it in rng.choice(num_items, size=n, replace=False):
            rows.append((u, int(it)))
    interactions = pd.DataFrame(rows, columns=["user_id", "item_id"])
    user_features = pd.DataFrame(
        {
            "user_id": range(num_users),
            "f1": rng.normal(size=num_users),
            "f2": rng.normal(size=num_users),
        }
    )
    model = RankFM(factors=6, loss="warp", max_samples=5, seed=0)
    model.fit(interactions, user_features=user_features, epochs=5)
    return model, interactions, user_features


def test_predict_cold_user_without_features_is_nan(fitted_model_with_user_features) -> None:
    model, _, _ = fitted_model_with_user_features
    pairs = pd.DataFrame([(99999, 0), (99999, 1)], columns=["user_id", "item_id"])
    scores = model.predict(pairs)
    assert np.all(np.isnan(scores))


def test_predict_cold_user_with_features_is_finite(fitted_model_with_user_features) -> None:
    model, _, _ = fitted_model_with_user_features
    new_user_features = pd.DataFrame({"user_id": [99999], "f1": [0.4], "f2": [-1.2]})
    pairs = pd.DataFrame([(99999, 0), (99999, 1)], columns=["user_id", "item_id"])
    scores = model.predict(pairs, new_user_features=new_user_features)
    assert np.all(np.isfinite(scores))


def test_predict_known_user_ignores_new_user_features(fitted_model_with_user_features) -> None:
    model, _, _ = fitted_model_with_user_features
    pairs = pd.DataFrame([(0, 1)], columns=["user_id", "item_id"])
    baseline = model.predict(pairs)

    # id 0 is a known user; supplying "new" features for it must have no effect
    dup_features = pd.DataFrame({"user_id": [0], "f1": [999.0], "f2": [-999.0]})
    with_dup = model.predict(pairs, new_user_features=dup_features)
    np.testing.assert_allclose(baseline, with_dup)


def test_predict_wrong_feature_column_count_raises(fitted_model_with_user_features) -> None:
    model, _, _ = fitted_model_with_user_features
    pairs = pd.DataFrame([(99999, 0)], columns=["user_id", "item_id"])
    bad_features = pd.DataFrame({"user_id": [99999], "only_one": [1.0]})
    with pytest.raises(ValueError):
        model.predict(pairs, new_user_features=bad_features)


def test_recommend_cold_user_with_features_fills_row(fitted_model_with_user_features) -> None:
    model, _, _ = fitted_model_with_user_features
    new_user_features = pd.DataFrame({"user_id": [99999], "f1": [0.4], "f2": [-1.2]})
    recs = model.recommend([0, 99999], n_items=5, new_user_features=new_user_features)

    assert recs.loc[0].notna().all()
    assert recs.loc[99999].notna().all()


def test_recommend_cold_user_without_features_is_nan_row(fitted_model_with_user_features) -> None:
    model, _, _ = fitted_model_with_user_features
    recs = model.recommend([0, 99999], n_items=5)
    assert recs.loc[99999].isna().all()


def test_recommend_cold_start_drop_only_removes_unresolved_cold_rows(
    fitted_model_with_user_features,
) -> None:
    model, _, _ = fitted_model_with_user_features
    new_user_features = pd.DataFrame({"user_id": [99999], "f1": [0.4], "f2": [-1.2]})
    recs = model.recommend(
        [0, 99999, 88888], n_items=5, new_user_features=new_user_features, cold_start="drop"
    )
    # 99999 is resolved via features and should survive; 88888 has no
    # features supplied and should be dropped
    assert set(recs.index) == {0, 99999}
