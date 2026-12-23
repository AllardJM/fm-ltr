"""Exact parity test: `rankfm_torch.evaluation.*` vs. the original `rankfm.evaluation.*`,
imported directly from the reference clone via `sys.path` injection.

No compilation is needed: `rankfm/rankfm/evaluation.py` only imports numpy,
pandas, and `rankfm.utils.get_data` (also pure Python), and `rankfm/rankfm/__init__.py`
is empty, so importing `rankfm.evaluation` never triggers the Cython extension
import that lives in `rankfm.rankfm`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import rankfm_torch.evaluation as new_eval

RANKFM_ROOT = Path(__file__).resolve().parents[2] / "rankfm"

if str(RANKFM_ROOT) not in sys.path:
    sys.path.insert(0, str(RANKFM_ROOT))

orig_eval = pytest.importorskip(
    "rankfm.evaluation", reason="original rankfm clone not available on this machine"
)


class FakeModel:
    """Duck-typed stand-in for a fitted model: fixed `.recommend()` output."""

    def __init__(self, recs: pd.DataFrame, item_id: pd.Series) -> None:
        self.is_fit = True
        self._recs = recs
        self.item_id = item_id

    def recommend(
        self, users: Any, n_items: int, filter_previous: bool, cold_start: str
    ) -> pd.DataFrame:
        recs = self._recs.loc[self._recs.index.isin(list(users))]
        if cold_start == "drop":
            return recs.dropna(how="any")
        return recs


@pytest.fixture
def fake_model() -> FakeModel:
    recs = pd.DataFrame(
        {
            0: [10, 20, 99],
            1: [11, 21, 98],
            2: [12, 22, 97],
        },
        index=[1, 2, 3],
    )
    item_id = pd.Series([10, 11, 12, 20, 21, 22, 97, 98, 99])
    return FakeModel(recs, item_id)


@pytest.fixture
def test_interactions() -> pd.DataFrame:
    return pd.DataFrame(
        [
            (1, 10),
            (1, 99),
            (2, 21),
            (2, 55),  # not recommended to user 2 -- exercises the "no match" path
            (3, 1),  # user 3 has zero relevant recommended items
        ],
        columns=["user_id", "item_id"],
    )


@pytest.mark.parametrize(
    "metric_name",
    ["hit_rate", "reciprocal_rank", "discounted_cumulative_gain", "precision", "recall"],
)
def test_metric_matches_original(
    metric_name: str, fake_model: FakeModel, test_interactions: pd.DataFrame
) -> None:
    new_fn = getattr(new_eval, metric_name)
    orig_fn = getattr(orig_eval, metric_name)

    new_value = new_fn(fake_model, test_interactions, k=3)
    orig_value = orig_fn(fake_model, test_interactions, k=3)
    assert new_value == pytest.approx(orig_value)


def test_diversity_matches_original(fake_model: FakeModel, test_interactions: pd.DataFrame) -> None:
    new_df = new_eval.diversity(fake_model, test_interactions, k=3)
    orig_df = orig_eval.diversity(fake_model, test_interactions, k=3)

    pd.testing.assert_frame_equal(
        new_df.reset_index(drop=True), orig_df.reset_index(drop=True), check_dtype=False
    )


@pytest.mark.parametrize("filter_previous", [True, False])
def test_hit_rate_matches_with_filter_previous(
    filter_previous: bool, fake_model: FakeModel, test_interactions: pd.DataFrame
) -> None:
    new_value = new_eval.hit_rate(
        fake_model, test_interactions, k=3, filter_previous=filter_previous
    )
    orig_value = orig_eval.hit_rate(
        fake_model, test_interactions, k=3, filter_previous=filter_previous
    )
    assert new_value == pytest.approx(orig_value)
