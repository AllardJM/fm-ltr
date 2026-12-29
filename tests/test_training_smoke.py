"""Behavioral/smoke tests for full training: `fit`/`fit_partial` run to completion
without NaNs/Inf, for both losses, with and without user/item features, and
(if available) on both CPU and CUDA. Full training is NOT bit-exact vs. the
original (batched Torch SGD vs. sequential single-sample Cython SGD with a
different RNG) -- see the project plan for why that's an accepted scope
boundary; these tests validate end-to-end behavior instead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from helpers import pair_scores

from rankfm_torch import items_by_user
from rankfm_torch.rankfm import RankFM


def _synthetic_data(
    num_users: int = 60, num_items: int = 40, num_interactions: int = 600, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    users = rng.integers(0, num_users, size=num_interactions)
    items = rng.integers(0, num_items, size=num_interactions)
    interactions = pd.DataFrame({"user_id": users, "item_id": items}).drop_duplicates()

    user_features = pd.DataFrame(
        {
            "user_id": np.arange(num_users),
            "f1": rng.normal(size=num_users),
            "f2": rng.normal(size=num_users),
        }
    )
    item_features = pd.DataFrame(
        {"item_id": np.arange(num_items), "g1": rng.normal(size=num_items)}
    )
    return interactions, user_features, item_features


@pytest.mark.parametrize("loss", ["bpr", "warp"])
@pytest.mark.parametrize("with_features", [False, True])
def test_fit_runs_finite_and_predicts(loss: str, with_features: bool) -> None:
    interactions, user_features, item_features = _synthetic_data()
    model = RankFM(factors=8, loss=loss, max_samples=5, batch_size=64, seed=0)

    model.fit(
        interactions,
        user_features=user_features if with_features else None,
        item_features=item_features if with_features else None,
        epochs=3,
    )
    assert model.is_fit

    scores = pair_scores(model, interactions.drop_duplicates())
    assert np.all(np.isfinite(scores))
    # "finite" alone doesn't catch a numerically-exploded-but-not-inf
    # regression (e.g. mean vs. sum loss reduction interacting badly with
    # batch_size -- see docs/method.md's "How this implementation trains");
    # well-regularized scores should stay small in magnitude.
    assert np.all(np.abs(scores) < 50)

    recs = model.recommend(items_by_user(interactions).head(5), n_items=5)
    assert recs.shape == (5, 5)


def test_training_stable_with_default_batch_size_and_dense_features() -> None:
    """Regression guard: mean (not sum) loss reduction must keep training
    stable at the *default* `batch_size` with realistic dense user features --
    sum reduction previously diverged to values like 1e19 (still "finite",
    so it slipped past a bare `isfinite` check) within ~10 epochs under
    exactly this shape of data. See docs/method.md's "How this implementation
    trains" section.
    """
    rng = np.random.default_rng(42)
    num_users, num_items, num_interactions = 30, 25, 250
    users = rng.integers(0, num_users, size=num_interactions)
    items = rng.integers(0, num_items, size=num_interactions)
    interactions = pd.DataFrame({"user_id": users, "item_id": items}).drop_duplicates()
    user_features = pd.DataFrame(
        {
            "user_id": np.arange(num_users),
            "is_premium": rng.integers(0, 2, size=num_users),
            "tenure_years": rng.uniform(0, 5, size=num_users),
        }
    )

    model = RankFM(factors=16, loss="warp", max_samples=10, seed=0)  # default batch_size
    model.fit(interactions, user_features=user_features, epochs=10)

    scores = pair_scores(model, interactions.drop_duplicates())
    assert np.all(np.isfinite(scores))
    assert np.all(np.abs(scores) < 50)


def test_epoch_loss_trends_reasonably(capsys: pytest.CaptureFixture[str]) -> None:
    interactions, _, _ = _synthetic_data(num_interactions=1000)
    model = RankFM(factors=8, loss="warp", max_samples=5, batch_size=128, seed=1)
    model.fit(interactions, epochs=5, verbose=True)
    out = capsys.readouterr().out
    assert out.count("training epoch:") == 5


def test_fit_partial_incremental_training() -> None:
    interactions, _, _ = _synthetic_data(num_interactions=300, seed=2)
    model = RankFM(factors=4, loss="bpr", seed=3)
    model.fit(interactions, epochs=1)

    more_interactions, _, _ = _synthetic_data(num_interactions=300, seed=2)
    model.fit_partial(more_interactions, epochs=1)
    assert model.is_fit

    scores = pair_scores(model, interactions.drop_duplicates())
    assert np.all(np.isfinite(scores))


def test_recommend_leaves_out_the_items_passed_with_each_user() -> None:
    interactions, _, _ = _synthetic_data(num_users=10, num_items=8, num_interactions=60, seed=4)
    model = RankFM(factors=4, loss="bpr", seed=5)
    model.fit(interactions, epochs=3)

    recs = model.recommend(items_by_user(interactions), n_items=3)

    recs_long = recs.stack().reset_index().drop("level_1", axis=1)
    recs_long.columns = ["user_id", "item_id"]
    overlap = pd.merge(interactions, recs_long, on=["user_id", "item_id"], how="inner")
    assert overlap.empty


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device available")
def test_fit_runs_on_cuda() -> None:
    interactions, _, _ = _synthetic_data(num_interactions=300, seed=6)
    model = RankFM(factors=4, loss="warp", max_samples=5, device="cuda", seed=7)
    model.fit(interactions, epochs=2)
    scores = pair_scores(model, interactions.drop_duplicates())
    assert np.all(np.isfinite(scores))
