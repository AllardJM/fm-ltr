"""Batched BPR/WARP loss, unified as one function (BPR is the ``num_candidates == 1`` case,
exactly as the original forces ``max_samples = 1`` when ``loss == 'bpr'``)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as functional
from torch import Tensor

from rankfm_torch.model import RankFMModule

MARGIN = 1.0


def regularization_penalty(
    model: RankFMModule,
    user_idx: Tensor,
    pos_item_idx: Tensor,
    neg_item_idx: Tensor,
    alpha: float,
    beta: float,
) -> Tensor:
    """L2 penalty applied only to the embedding rows touched by this batch.

    Because PyTorch autograd only produces gradients for rows appearing in the
    computational graph, summing this term into the loss reproduces the
    original's "lazy" per-sample regularization -- only rows actually touched
    by a sample get decayed -- at the batch level (cf. ``_rankfm.pyx:278-326``).
    The one accepted deviation, documented in the project plan: a row touched
    by several samples in one batch gets one synchronous decay here instead of
    several sequential decays, a standard mini-batch SGD approximation.
    """
    w_i_pos = model.w_i[pos_item_idx]
    w_i_neg = model.w_i[neg_item_idx]
    v_u = model.v_u[user_idx]
    v_i_pos = model.v_i[pos_item_idx]
    v_i_neg = model.v_i[neg_item_idx]

    reg = alpha * (
        (w_i_pos**2).sum()
        + (w_i_neg**2).sum()
        + (v_u**2).sum()
        + (v_i_pos**2).sum()
        + (v_i_neg**2).sum()
    )

    x_uf = model.x_uf[user_idx]  # (B, P)
    x_if_pos = model.x_if[pos_item_idx]  # (B, Q)
    x_if_neg = model.x_if[neg_item_idx]  # (B, Q)

    # counts, not per-sample masks: sum_b indicator[b,p] * v_uf[p]**2 ==
    # count[p] * v_uf[p]**2 since v_uf is one shared table, not per-sample --
    # equivalent to the original's per-sample "if x_uf[u,p]==0: continue"
    # (_rankfm.pyx:314-316) but O(P*F) instead of O(B*P*F).
    active_p_counts = (x_uf != 0).float().sum(dim=0)  # (P,)
    reg = reg + beta * (active_p_counts.unsqueeze(-1) * (model.v_uf**2)).sum()

    # cf. _rankfm.pyx:322-323: "if x_if[i,q] - x_if[j,q] == 0: continue"
    active_q_counts = ((x_if_pos - x_if_neg) != 0).float().sum(dim=0)  # (Q,)
    reg = reg + beta * (active_q_counts.unsqueeze(-1) * (model.v_if**2)).sum()

    return reg


def resolve_warp_candidates(
    pairwise_utility: Tensor, negative_candidates: Tensor, num_items: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Batched equivalent of the original's sequential WARP sampling loop.

    Reproduces the original's sequential WARP sampling loop
    (``_rankfm.pyx:241-269``) in batched form: rather than drawing negative
    candidates one at a time with early stopping once
    ``pairwise_utility < MARGIN``, all ``num_candidates`` candidates are drawn
    up front (by the caller), and the same two quantities the original
    computes -- the first stopping point (``sampled``) and the minimum
    pairwise utility among only the candidates that would have actually been
    drawn up to that point -- are computed here via masking. Given the same
    candidate draws this is an exact reproduction of that logic, not merely an
    approximation of it; see the project plan for why the *draws themselves*
    (batched Torch RNG vs. the original's sequential Mersenne-Twister stream)
    cannot be made bit-identical.

    :param pairwise_utility: ``(B, S)`` = ``score(u,i) - score(u,j)`` for each
        of the ``S`` candidate negatives ``j`` drawn per positive.
    :param negative_candidates: ``(B, S)`` the same candidate item indices
        `pairwise_utility` was computed against.
    :param num_items: total number of items (I), for the multiplier formula.
    :return: ``(chosen_neg_item, min_utility, sampled, multiplier)``, each shape ``(B,)``.
    """
    batch_size, num_candidates = negative_candidates.shape
    below_margin = pairwise_utility < MARGIN

    positions = torch.arange(num_candidates, device=pairwise_utility.device)
    positions = positions.unsqueeze(0).expand(batch_size, num_candidates)
    first_hit_or_none = torch.where(
        below_margin, positions, torch.full_like(positions, num_candidates)
    )
    first_hit = first_hit_or_none.min(dim=1).values  # in [0, S]; S means "never hit margin"
    sampled = torch.clamp(first_hit + 1, max=num_candidates).float()  # cf. _rankfm.pyx:247,266

    valid_mask = positions < sampled.unsqueeze(1).long()
    masked_utility = pairwise_utility.masked_fill(~valid_mask, float("inf"))
    min_utility, min_idx = masked_utility.min(dim=1)  # cf. _rankfm.pyx:259-261 running min
    chosen_neg_item = negative_candidates.gather(1, min_idx.unsqueeze(1)).squeeze(1)

    multiplier = torch.log((num_items - 1) / sampled) / math.log(num_items)  # cf. _rankfm.pyx:269
    return chosen_neg_item, min_utility, sampled, multiplier


def pairwise_batch_loss(
    model: RankFMModule,
    user_idx: Tensor,
    pos_item_idx: Tensor,
    sample_weight: Tensor,
    negative_candidates: Tensor,
    alpha: float,
    beta: float,
) -> Tensor:
    """Mean per-sample (data + regularization) loss for one training batch.

    Reproduces the original's sequential WARP sampling loop
    (``_rankfm.pyx:241-269``) in batched form: rather than drawing negative
    candidates one at a time with early stopping once
    ``pairwise_utility < MARGIN``, all ``num_candidates`` candidates are drawn
    up front, and the same two quantities the original computes -- the first
    stopping point (``sampled``) and the minimum pairwise utility among only
    the candidates that would have actually been drawn up to that point -- are
    computed via masking. Given the same candidate draws this is an exact
    reproduction of that logic, not merely an approximation of it; see the
    project plan for why the *draws themselves* (batched Torch RNG vs. the
    original's sequential Mersenne-Twister stream) cannot be made bit-identical.

    Uses **mean** reduction (divides the summed data + regularization loss by
    the batch size) so that the effective step size for a given
    `learning_rate` is invariant to `batch_size` -- summing instead would
    scale the gradient magnitude with batch size while the original's
    per-sample learning rate defaults stay fixed, which reliably diverges at
    realistic batch sizes whenever feature-factor terms are involved (verified
    empirically: batch sizes beyond a couple dozen blow up within a handful of
    epochs under sum reduction, with SGD at `learning_rate=0.1`). Mean
    reduction is standard mini-batch practice and keeps the step on *shared*
    parameters (feature weights, popular items) independent of `batch_size`.
    The flip side: a parameter used by only one row of the batch -- most user
    and item embeddings -- gets that row's gradient divided by `batch_size`,
    so under plain SGD it learns more slowly as the batch grows. The default
    Adagrad optimizer normalizes that scale away (see
    `rankfm_torch.training.build_optimizer`).

    :param negative_candidates: ``(B, S)`` sampled negative item indices per
        positive; ``S == 1`` reproduces BPR (the original's forced
        ``max_samples = 1`` case), ``S == max_samples`` reproduces WARP.
    """
    batch_size, num_candidates = negative_candidates.shape

    pos_score = model.score_batch(user_idx, pos_item_idx)  # (B,)
    expanded_user_idx = user_idx.unsqueeze(1).expand(batch_size, num_candidates)
    neg_scores = model.score_batch(expanded_user_idx, negative_candidates)  # (B, S)
    pairwise_utility = pos_score.unsqueeze(1) - neg_scores  # (B, S)

    chosen_neg_item, min_utility, _sampled, multiplier = resolve_warp_candidates(
        pairwise_utility, negative_candidates, model.num_items
    )

    data_loss = (sample_weight * multiplier * (-functional.logsigmoid(min_utility))).sum()
    reg = regularization_penalty(model, user_idx, pos_item_idx, chosen_neg_item, alpha, beta)
    return (data_loss + reg) / batch_size
