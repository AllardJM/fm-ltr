"""Exact parity test: `resolve_warp_candidates` (batched) vs. a literal transcription
of the original's sequential WARP sampling loop (`_rankfm.pyx:241-269`), given
identical pre-drawn candidate utility scores. Also a statistical check that
`sample_negatives` avoids each user's observed items.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from rankfm_torch.losses import resolve_warp_candidates
from rankfm_torch.observed import ObservedItems
from rankfm_torch.sampling import sample_negatives

MARGIN = 1.0


def reference_warp_selection(
    pos_score: float, candidate_scores: list[float], candidates: list[int], num_items: int
) -> tuple[int, int, float]:
    """Literal transcription of `_rankfm.pyx:241-269`'s per-sample loop.

    :param candidate_scores: scores for each candidate, in the order drawn.
    :param candidates: the candidate item indices, same order.
    :return: (chosen negative item, `sampled` counter, `multiplier`).
    """
    min_index = -1
    min_pairwise_utility = 1e6
    sampled = 0
    for idx in range(len(candidates)):
        sampled = idx + 1
        pairwise_utility = pos_score - candidate_scores[idx]
        if pairwise_utility < min_pairwise_utility:
            min_index = candidates[idx]
            min_pairwise_utility = pairwise_utility
        if pairwise_utility < MARGIN:
            break
    multiplier = math.log((num_items - 1) / sampled) / math.log(num_items)
    return min_index, sampled, multiplier


def test_resolve_warp_candidates_matches_reference_loop() -> None:
    rng = np.random.default_rng(0)
    num_items = 37
    batch_size = 64
    num_candidates = 8

    pos_scores = rng.normal(size=batch_size)
    candidate_scores = rng.normal(size=(batch_size, num_candidates))
    candidates = rng.integers(0, num_items, size=(batch_size, num_candidates))

    pairwise_utility = torch.from_numpy(pos_scores[:, None] - candidate_scores)
    chosen, _min_utility, sampled, multiplier = resolve_warp_candidates(
        pairwise_utility, torch.from_numpy(candidates), num_items
    )

    for row in range(batch_size):
        exp_chosen, exp_sampled, exp_multiplier = reference_warp_selection(
            pos_scores[row], candidate_scores[row].tolist(), candidates[row].tolist(), num_items
        )
        assert int(chosen[row]) == exp_chosen
        assert int(sampled[row]) == exp_sampled
        assert math.isclose(float(multiplier[row]), exp_multiplier, rel_tol=1e-6)


def test_resolve_warp_candidates_bpr_single_candidate() -> None:
    # BPR is the original's forced max_samples=1 special case
    rng = np.random.default_rng(1)
    num_items = 20
    batch_size = 10

    pos_scores = rng.normal(size=batch_size)
    candidate_scores = rng.normal(size=(batch_size, 1))
    candidates = rng.integers(0, num_items, size=(batch_size, 1))

    pairwise_utility = torch.from_numpy(pos_scores[:, None] - candidate_scores)
    chosen, _min_utility, sampled, multiplier = resolve_warp_candidates(
        pairwise_utility, torch.from_numpy(candidates), num_items
    )

    # sampled must always be 1 for a single candidate, regardless of margin
    assert torch.all(sampled == 1.0)
    expected_multiplier = math.log((num_items - 1) / 1) / math.log(num_items)
    assert torch.allclose(multiplier, torch.full_like(multiplier, expected_multiplier))
    assert torch.equal(chosen, torch.from_numpy(candidates[:, 0]))


def test_sample_negatives_avoids_observed_items() -> None:
    num_users, num_items = 5, 50
    rng = np.random.default_rng(2)
    # each user observes a modest fraction (20%) of items -- a realistic density
    # for stress-testing rejection sampling with the default max_retries
    observed_per_user = 10
    observed_user = np.repeat(np.arange(num_users), observed_per_user)
    observed_item = np.array(
        [rng.choice(num_items, size=observed_per_user, replace=False) for _ in range(num_users)]
    ).reshape(-1)
    observed = ObservedItems.build(observed_user, observed_item, num_items)
    observed_keys = torch.from_numpy(observed.keys).long()

    generator = torch.Generator().manual_seed(42)
    user_idx = torch.arange(num_users).repeat(500)  # many draws per user
    negatives = sample_negatives(
        user_idx, num_items, observed_keys, num_candidates=3, generator=generator
    )  # default max_retries

    is_observed = observed.is_observed(
        user_idx.numpy().repeat(3), negatives.numpy().reshape(-1)
    )
    # with 20% density and the default (small) number of retries, residual
    # collisions should be rare: ~0.2**(max_retries+1)
    assert is_observed.mean() < 0.01


def test_sample_negatives_shape() -> None:
    generator = torch.Generator().manual_seed(0)
    empty_observed = ObservedItems.build(np.array([]), np.array([]), 10)
    observed_keys = torch.from_numpy(empty_observed.keys).long()
    user_idx = torch.tensor([0, 1, 2])
    negatives = sample_negatives(
        user_idx, 10, observed_keys, num_candidates=4, generator=generator
    )
    assert negatives.shape == (3, 4)
