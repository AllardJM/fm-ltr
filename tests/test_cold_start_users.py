"""Cold-start scoring for brand-new users (never seen at fit time) who supply
side features at call time -- new capability beyond the original rankfm,
which has no such mechanism at all.

The core mathematical claim being tested: treating a cold-start user as
having `v_u = 0` and substituting into the full scoring equation is
*exactly* what the inference path (`RankFMModule.user_terms` with
`known=False`) computes: the two terms that depend on `v_u` vanish. See `docs/method.md`'s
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


def _cold_pair_scores(
    module: RankFMModule, item_idx: torch.Tensor, x_uf_new: torch.Tensor
) -> torch.Tensor:
    """Scores for (cold user, item) pairs through the general inference path."""
    n = len(item_idx)
    user_full, user_latent = module.user_terms(
        torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.bool), x_uf_new
    )
    bias, latent, factor = module.item_terms()
    return module.pair_scores(
        user_full, user_latent, bias[item_idx], latent[item_idx], factor[item_idx]
    )


def test_cold_user_scores_match_zero_v_u_substitution() -> None:
    """Scoring a user with no learned vector must equal the full equation with
    v_u=0 and x_uf=x_uf_new -- the exact algebraic claim."""
    module = _build_module(
        num_users=6, num_items=8, factors=4, num_user_features=3, num_item_features=2
    )

    rng = np.random.default_rng(1)
    x_uf_new = torch.from_numpy(rng.normal(size=(5, 3)).astype(np.float32))
    item_idx = torch.from_numpy(rng.integers(0, 8, size=5))

    cold_scores = _cold_pair_scores(module, item_idx, x_uf_new)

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


def test_known_user_terms_reproduce_score_batch_and_all_item_scores() -> None:
    """With stored features and learned vectors the general path is the training equation."""
    module = _build_module(
        num_users=6, num_items=8, factors=4, num_user_features=3, num_item_features=2
    )
    users = torch.arange(6)
    with torch.no_grad():
        user_full, user_latent = module.user_terms(
            users, torch.ones(6, dtype=torch.bool), module.x_uf[users]
        )
        bias, latent, factor = module.item_terms()
        dense = module.matrix_scores(user_full, user_latent, bias, latent, factor)
        expected = module.all_item_scores(users)
        items = torch.tensor([0, 3, 7, 1, 2, 5])
        pairs = module.pair_scores(
            user_full, user_latent, bias[items], latent[items], factor[items]
        )
        expected_pairs = module.score_batch(users, items)
    np.testing.assert_allclose(dense.numpy(), expected.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pairs.numpy(), expected_pairs.numpy(), rtol=1e-5, atol=1e-5)


def test_matrix_scores_match_pair_scores_for_cold_users() -> None:
    module = _build_module(
        num_users=4, num_items=6, factors=3, num_user_features=2, num_item_features=2
    )
    rng = np.random.default_rng(2)
    x_uf_new = torch.from_numpy(rng.normal(size=(3, 2)).astype(np.float32))

    with torch.no_grad():
        user_full, user_latent = module.user_terms(
            torch.zeros(3, dtype=torch.long), torch.zeros(3, dtype=torch.bool), x_uf_new
        )
        dense = module.matrix_scores(user_full, user_latent, *module.item_terms())  # (3, 6)

    for row in range(3):
        item_idx = torch.arange(6)
        expanded = x_uf_new[row].unsqueeze(0).expand(6, -1)
        with torch.no_grad():
            per_item = _cold_pair_scores(module, item_idx, expanded)
        np.testing.assert_allclose(dense[row].numpy(), per_item.numpy(), rtol=1e-5, atol=1e-5)


def test_cold_scores_reduce_to_item_popularity_when_no_features() -> None:
    """If x_uf_new is all zeros too, the score should reduce to w_i + item-feature bias."""
    module = _build_module(
        num_users=4, num_items=5, factors=3, num_user_features=2, num_item_features=2
    )
    item_idx = torch.arange(5)
    x_uf_zero = torch.zeros(5, 2)

    with torch.no_grad():
        cold_scores = _cold_pair_scores(module, item_idx, x_uf_zero)
        expected = module.w_i + module.x_if @ module.w_if

    np.testing.assert_allclose(cold_scores.numpy(), expected.numpy(), rtol=1e-5, atol=1e-5)


def test_new_item_terms_have_no_bias_or_vector() -> None:
    """A new item contributes only through its features: zero w_i and zero v_i."""
    module = _build_module(
        num_users=4, num_items=5, factors=3, num_user_features=2, num_item_features=2
    )
    x_new = torch.tensor([[0.5, -2.0]])
    with torch.no_grad():
        bias, latent, factor = module.item_terms(torch.cat([module.x_if, x_new]), num_new=1)
        known_bias, known_latent, known_factor = module.item_terms()

    assert bias.shape == (6,) and latent.shape == (6, 3) and factor.shape == (6, 3)
    np.testing.assert_allclose(bias[:5].numpy(), known_bias.numpy(), rtol=1e-6)
    np.testing.assert_allclose(factor[:5].numpy(), known_factor.numpy(), rtol=1e-6)
    assert torch.equal(latent[:5], known_latent) and torch.count_nonzero(latent[5]) == 0
    np.testing.assert_allclose(bias[5].item(), float((x_new[0] @ module.w_if).detach()), rtol=1e-5)
    np.testing.assert_allclose(
        factor[5].numpy(), (x_new[0] @ module.v_if).detach().numpy(), rtol=1e-5
    )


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
# RankFM.score / RankFM.recommend end to end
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


def _pairs(user: int, items: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"user_id": [user], "items": [items]})


def test_score_cold_user_without_features_is_nan(fitted_model_with_user_features) -> None:
    model, _, _ = fitted_model_with_user_features
    scores = model.score(_pairs(99999, [0, 1]))["score"]
    assert len(scores) == 2 and scores.isna().all()


def test_score_cold_user_with_features_is_finite(fitted_model_with_user_features) -> None:
    model, _, _ = fitted_model_with_user_features
    new_user = pd.DataFrame({"user_id": [99999], "f1": [0.4], "f2": [-1.2]})
    out = model.score(_pairs(99999, [0, 1]), user_features=new_user)
    assert np.all(np.isfinite(out["score"])) and out["rank"].tolist() == [1, 2]


def test_score_known_user_features_are_replaced_for_the_call(
    fitted_model_with_user_features,
) -> None:
    model, _, _ = fitted_model_with_user_features
    baseline = model.score(_pairs(0, [1, 2, 3])).sort_values("item_id")["score"].to_numpy()

    # id 0 is a known user: the supplied row is used instead of the stored one...
    override = pd.DataFrame({"user_id": [0], "f1": [999.0], "f2": [-999.0]})
    changed = model.score(_pairs(0, [1, 2, 3]), user_features=override)
    assert not np.allclose(baseline, changed.sort_values("item_id")["score"].to_numpy())
    # ...and only for that call
    again = model.score(_pairs(0, [1, 2, 3])).sort_values("item_id")["score"].to_numpy()
    np.testing.assert_allclose(baseline, again)


def test_score_wrong_feature_column_count_raises(fitted_model_with_user_features) -> None:
    model, _, _ = fitted_model_with_user_features
    bad_features = pd.DataFrame({"user_id": [99999], "only_one": [1.0]})
    with pytest.raises(ValueError):
        model.score(_pairs(99999, [0]), user_features=bad_features)


def test_recommend_cold_user_with_features_fills_row(fitted_model_with_user_features) -> None:
    model, _, _ = fitted_model_with_user_features
    new_user = pd.DataFrame({"user_id": [99999], "f1": [0.4], "f2": [-1.2]})
    recs = model.recommend([0, 99999], n_items=5, user_features=new_user)

    assert recs.loc[0].notna().all()
    assert recs.loc[99999].notna().all()


def test_recommend_cold_user_exclusions_apply(fitted_model_with_user_features) -> None:
    model, _, _ = fitted_model_with_user_features
    new_user = pd.DataFrame({"user_id": [99999], "f1": [0.4], "f2": [-1.2]})
    plain = model.recommend([99999], n_items=3, user_features=new_user)
    top = plain.loc[99999].tolist()
    table = pd.DataFrame({"user_id": [99999], "items": [top[:2]]})
    filtered = model.recommend(table, n_items=3, user_features=new_user)
    assert not set(filtered.loc[99999].tolist()) & set(top[:2])
    assert filtered.loc[99999].iloc[0] == top[2]


def test_recommend_cold_user_without_features_is_nan_row(fitted_model_with_user_features) -> None:
    model, _, _ = fitted_model_with_user_features
    recs = model.recommend([0, 99999], n_items=5)
    assert recs.loc[99999].isna().all()


def test_recommend_cold_start_drop_only_removes_unresolved_cold_rows(
    fitted_model_with_user_features,
) -> None:
    model, _, _ = fitted_model_with_user_features
    new_user = pd.DataFrame({"user_id": [99999], "f1": [0.4], "f2": [-1.2]})
    recs = model.recommend(
        [0, 99999, 88888], n_items=5, user_features=new_user, cold_start="drop"
    )
    # 99999 is resolved via features and should survive; 88888 has no
    # features supplied and should be dropped
    assert set(recs.index) == {0, 99999}
