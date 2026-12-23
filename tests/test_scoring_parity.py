"""Exact parity test: `RankFMModule.score_batch` vs. a hand-transcribed pure-NumPy
reference of `_rankfm.pyx`'s `compute_ui_utility` (lines 48-89).

No compilation of the original's Cython extension is required or possible in
this environment (no gcc/Cython) -- this reference is transcribed directly
from the read source and is the primary correctness check for the scoring
equation.
"""

from __future__ import annotations

import numpy as np
import torch

from rankfm_torch.model import RankFMModule


def reference_utility(
    x_uf_row: np.ndarray,
    x_if_row: np.ndarray,
    w_i_val: float,
    w_if: np.ndarray,
    v_u_row: np.ndarray,
    v_i_row: np.ndarray,
    v_uf: np.ndarray,
    v_if: np.ndarray,
) -> float:
    """Direct transcription of `compute_ui_utility` (_rankfm.pyx:48-89), one (u,i) pair."""
    factors = v_u_row.shape[0]
    num_user_features = v_uf.shape[0]
    num_item_features = v_if.shape[0]

    res = w_i_val
    for f in range(factors):
        res += v_u_row[f] * v_i_row[f]

    if np.any(x_uf_row):
        for p in range(num_user_features):
            if x_uf_row[p] == 0.0:
                continue
            for f in range(factors):
                res += x_uf_row[p] * (v_uf[p, f] * v_i_row[f])

    if np.any(x_if_row):
        for q in range(num_item_features):
            res += x_if_row[q] * w_if[q]
            for f in range(factors):
                res += x_if_row[q] * (v_if[q, f] * v_u_row[f])

    return float(res)


def reference_score_batch(
    user_idx: np.ndarray,
    item_idx: np.ndarray,
    w_i: np.ndarray,
    w_if: np.ndarray,
    v_u: np.ndarray,
    v_i: np.ndarray,
    v_uf: np.ndarray,
    v_if: np.ndarray,
    x_uf: np.ndarray,
    x_if: np.ndarray,
) -> np.ndarray:
    scores = np.empty(len(user_idx), dtype=np.float64)
    for k in range(len(user_idx)):
        u, i = int(user_idx[k]), int(item_idx[k])
        scores[k] = reference_utility(
            x_uf[u], x_if[i], w_i[i], w_if, v_u[u], v_i[i], v_uf, v_if
        )
    return scores


def _build_module(
    num_users: int,
    num_items: int,
    factors: int,
    x_uf: np.ndarray,
    x_if: np.ndarray,
    rng: np.random.Generator,
) -> RankFMModule:
    module = RankFMModule(
        num_users=num_users,
        num_items=num_items,
        factors=factors,
        sigma=0.1,
        alpha=0.01,
        beta=0.1,
        x_uf=torch.from_numpy(x_uf.astype(np.float32)),
        x_if=torch.from_numpy(x_if.astype(np.float32)),
        user_features_supplied=x_uf.shape[1] > 1,
        item_features_supplied=x_if.shape[1] > 1,
    )
    with torch.no_grad():
        module.w_i.copy_(torch.from_numpy(rng.normal(size=num_items).astype(np.float32)))
        module.w_if.copy_(torch.from_numpy(rng.normal(size=x_if.shape[1]).astype(np.float32)))
        module.v_u.copy_(torch.from_numpy(rng.normal(size=(num_users, factors)).astype(np.float32)))
        module.v_i.copy_(torch.from_numpy(rng.normal(size=(num_items, factors)).astype(np.float32)))
        module.v_uf.copy_(
            torch.from_numpy(rng.normal(size=(x_uf.shape[1], factors)).astype(np.float32))
        )
        module.v_if.copy_(
            torch.from_numpy(rng.normal(size=(x_if.shape[1], factors)).astype(np.float32))
        )
    return module


def _compare(module: RankFMModule, user_idx: np.ndarray, item_idx: np.ndarray) -> None:
    with torch.no_grad():
        got = module.score_batch(
            torch.from_numpy(user_idx.astype(np.int64)), torch.from_numpy(item_idx.astype(np.int64))
        ).numpy()
    expected = reference_score_batch(
        user_idx,
        item_idx,
        module.w_i.detach().numpy(),
        module.w_if.detach().numpy(),
        module.v_u.detach().numpy(),
        module.v_i.detach().numpy(),
        module.v_uf.detach().numpy(),
        module.v_if.detach().numpy(),
        module.x_uf.numpy(),
        module.x_if.numpy(),
    )
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)


def test_scoring_parity_no_features() -> None:
    rng = np.random.default_rng(0)
    num_users, num_items, factors = 6, 8, 3
    x_uf = np.zeros((num_users, 1))
    x_if = np.zeros((num_items, 1))
    module = _build_module(num_users, num_items, factors, x_uf, x_if, rng)

    user_idx = rng.integers(0, num_users, size=50)
    item_idx = rng.integers(0, num_items, size=50)
    _compare(module, user_idx, item_idx)


def test_scoring_parity_user_features_only() -> None:
    rng = np.random.default_rng(1)
    num_users, num_items, factors = 5, 7, 4
    x_uf = rng.normal(size=(num_users, 3))
    x_if = np.zeros((num_items, 1))
    module = _build_module(num_users, num_items, factors, x_uf, x_if, rng)

    user_idx = rng.integers(0, num_users, size=40)
    item_idx = rng.integers(0, num_items, size=40)
    _compare(module, user_idx, item_idx)


def test_scoring_parity_item_features_only() -> None:
    rng = np.random.default_rng(2)
    num_users, num_items, factors = 5, 7, 4
    x_uf = np.zeros((num_users, 1))
    x_if = rng.normal(size=(num_items, 2))
    module = _build_module(num_users, num_items, factors, x_uf, x_if, rng)

    user_idx = rng.integers(0, num_users, size=40)
    item_idx = rng.integers(0, num_items, size=40)
    _compare(module, user_idx, item_idx)


def test_scoring_parity_both_features() -> None:
    rng = np.random.default_rng(3)
    num_users, num_items, factors = 6, 9, 5
    x_uf = rng.normal(size=(num_users, 4))
    x_if = rng.normal(size=(num_items, 3))
    module = _build_module(num_users, num_items, factors, x_uf, x_if, rng)

    user_idx = rng.integers(0, num_users, size=60)
    item_idx = rng.integers(0, num_items, size=60)
    _compare(module, user_idx, item_idx)


def test_scoring_parity_sparse_features_with_zero_entries() -> None:
    # exercises the reference's `if x_uf_row[p] == 0.0: continue` branch
    rng = np.random.default_rng(4)
    num_users, num_items, factors = 5, 5, 3
    x_uf = rng.normal(size=(num_users, 3))
    x_uf[x_uf < 0] = 0.0
    x_if = rng.normal(size=(num_items, 3))
    x_if[x_if < 0] = 0.0
    module = _build_module(num_users, num_items, factors, x_uf, x_if, rng)

    user_idx = np.arange(num_users)
    item_idx = np.arange(num_items)
    _compare(module, user_idx, item_idx)


def test_all_item_scores_matches_score_batch() -> None:
    rng = np.random.default_rng(5)
    num_users, num_items, factors = 4, 6, 3
    x_uf = rng.normal(size=(num_users, 2))
    x_if = rng.normal(size=(num_items, 2))
    module = _build_module(num_users, num_items, factors, x_uf, x_if, rng)

    user_idx = torch.arange(num_users)
    with torch.no_grad():
        dense = module.all_item_scores(user_idx)  # (U, I)

    for u in range(num_users):
        item_idx = torch.arange(num_items)
        expanded_user = torch.full((num_items,), u, dtype=torch.long)
        with torch.no_grad():
            row = module.score_batch(expanded_user, item_idx)
        np.testing.assert_allclose(dense[u].numpy(), row.numpy(), rtol=1e-4, atol=1e-4)
