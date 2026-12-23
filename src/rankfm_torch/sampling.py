"""Vectorized negative-item sampling for BPR/WARP training."""

from __future__ import annotations

import torch
from torch import Tensor


def sample_negatives(
    user_idx: Tensor,
    num_items: int,
    observed_keys: Tensor,
    num_candidates: int,
    generator: torch.Generator | None = None,
    max_retries: int = 4,
) -> Tensor:
    """Draw ``num_candidates`` random negative item indices per user in ``user_idx``.

    Vectorized rejection sampling against the sorted ``observed_keys`` array
    (``user_idx * num_items + item_idx``, see
    :class:`rankfm_torch.observed.ObservedItems`): replaces the original's
    per-sample ``while True: j = rand() % I; if not in observed: break`` loop
    (``_rankfm.pyx:250-253``) with a batched version that redraws any candidate
    landing on an observed item, up to ``max_retries`` times. A tiny residual
    chance of an observed item surviving after ``max_retries`` is an accepted,
    documented approximation of the original's exact rejection loop -- batched
    training is inherently an approximation of the fully sequential
    single-sample SGD the original performs.

    :param user_idx: ``(B,)`` tensor of user indices to sample negatives for.
    :param num_items: total number of items (I).
    :param observed_keys: sorted 1-D tensor of ``user_idx * num_items + item_idx``
        combined keys marking every observed (user, item) pair.
    :param num_candidates: number of negative candidates to draw per user
        (1 for BPR, ``max_samples`` for WARP).
    :param generator: optional ``torch.Generator`` for reproducibility.
    :param max_retries: number of vectorized resample passes for rejected draws.
    :return: ``(B, num_candidates)`` tensor of sampled negative item indices.
    """
    device = user_idx.device
    batch_size = user_idx.shape[0]
    shape = (batch_size, num_candidates)

    candidates = torch.randint(0, num_items, shape, generator=generator, device=device)
    user_idx_col = user_idx.unsqueeze(1)

    for _ in range(max_retries):
        if observed_keys.numel() == 0:
            break
        keys = (user_idx_col * num_items + candidates).long()
        pos = torch.searchsorted(observed_keys, keys).clamp(max=observed_keys.numel() - 1)
        is_observed = observed_keys[pos] == keys
        if not bool(is_observed.any()):
            break
        redraw = torch.randint(0, num_items, shape, generator=generator, device=device)
        candidates = torch.where(is_observed, redraw, candidates)

    return candidates
