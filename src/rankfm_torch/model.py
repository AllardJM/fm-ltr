"""PyTorch module implementing the RankFM factorization-machine scoring equation."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class RankFMModule(nn.Module):
    """Holds all model weights and computes the batched utility score.

    Score for a (user, item) pair, exactly mirroring ``_rankfm.pyx``'s
    ``compute_ui_utility`` (lines 48-89)::

        score(u,i) = w_i[i]
                   + dot(v_u[u], v_i[i])
                   + sum_p x_uf[u,p] * dot(v_uf[p], v_i[i])
                   + dot(x_if[i], w_if)
                   + sum_q x_if[i,q] * dot(v_if[q], v_u[u])

    Deliberately no user bias and no direct user-feature linear term: those are
    constant across items for a fixed user and cancel out in the pairwise
    BPR/WARP loss, so the original never models them and neither does this port.
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        factors: int,
        sigma: float,
        alpha: float,
        beta: float,
        x_uf: Tensor,
        x_if: Tensor,
        user_features_supplied: bool,
        item_features_supplied: bool,
    ) -> None:
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.factors = factors

        num_user_features = x_uf.shape[1]
        num_item_features = x_if.shape[1]

        # scalar weights: item bias and item-feature linear term, both zero-initialized
        self.w_i: Tensor = nn.Parameter(torch.zeros(num_items))
        self.w_if: Tensor = nn.Parameter(torch.zeros(num_item_features))

        # core user/item latent factors, drawn from N(0, sigma)
        self.v_u: Tensor = nn.Parameter(torch.randn(num_users, factors) * sigma)
        self.v_i: Tensor = nn.Parameter(torch.randn(num_items, factors) * sigma)

        # feature-factor weights: randomly initialized only if the respective
        # features were actually supplied, else held at zero so an unused
        # feature block can never influence the score (cf. rankfm.py:230-244)
        feature_scale = (alpha / beta) * sigma
        self.v_uf: Tensor
        if user_features_supplied:
            self.v_uf = nn.Parameter(torch.randn(num_user_features, factors) * feature_scale)
        else:
            self.v_uf = nn.Parameter(torch.zeros(num_user_features, factors))
        self.v_if: Tensor
        if item_features_supplied:
            self.v_if = nn.Parameter(torch.randn(num_item_features, factors) * feature_scale)
        else:
            self.v_if = nn.Parameter(torch.zeros(num_item_features, factors))

        # dense feature matrices are data, not learned parameters, but should
        # still move with .to(device)/.to(dtype)
        self.x_uf: Tensor
        self.x_if: Tensor
        self.register_buffer("x_uf", x_uf)
        self.register_buffer("x_if", x_if)

    def score_batch(self, user_idx: Tensor, item_idx: Tensor) -> Tensor:
        """Batched utility score for parallel (user_idx[k], item_idx[k]) pairs.

        `user_idx`/`item_idx` may share any common leading shape (e.g. ``(B,)``
        for positives, or ``(B, S)`` for a batch of ``S`` negative candidates
        per positive) -- embedding lookups and matmuls broadcast naturally over
        any extra dimensions.
        """
        v_u = self.v_u[user_idx]  # (..., F)
        v_i = self.v_i[item_idx]  # (..., F)
        x_uf = self.x_uf[user_idx]  # (..., P)
        x_if = self.x_if[item_idx]  # (..., Q)

        term1 = self.w_i[item_idx]  # cf. _rankfm.pyx:65 -- res = w_i
        term2 = (v_u * v_i).sum(-1)  # cf. _rankfm.pyx:67-69

        user_feat_factor = x_uf @ self.v_uf  # sum_p x_uf[u,p] * v_uf[p,:]
        term3 = (user_feat_factor * v_i).sum(-1)  # cf. _rankfm.pyx:71-77

        term4 = x_if @ self.w_if  # cf. _rankfm.pyx:79-84

        item_feat_factor = x_if @ self.v_if  # sum_q x_if[i,q] * v_if[q,:]
        term5 = (item_feat_factor * v_u).sum(-1)  # cf. _rankfm.pyx:79,85-87

        return term1 + term2 + term3 + term4 + term5

    def all_item_scores(self, user_idx: Tensor) -> Tensor:
        """Dense ``(B, num_items)`` score matrix for a batch of users against every item.

        Used by ``recommend()``/bulk ``predict()``; replaces the original's
        O(users * items) Python double loop (``_rankfm.pyx:432-458``) with
        matrix multiplies -- same equation, vectorized over all items at once.
        """
        v_u = self.v_u[user_idx]  # (B, F)
        x_uf = self.x_uf[user_idx]  # (B, P)

        term1 = self.w_i.unsqueeze(0)  # (1, I)
        term2 = v_u @ self.v_i.t()  # (B, I)
        user_feat_factor = x_uf @ self.v_uf  # (B, F)
        term3 = user_feat_factor @ self.v_i.t()  # (B, I)
        term4 = (self.x_if @ self.w_if).unsqueeze(0)  # (1, I)
        item_feat_factor = self.x_if @ self.v_if  # (I, F)
        term5 = v_u @ item_feat_factor.t()  # (B, I)

        return term1 + term2 + term3 + term4 + term5

    def score_cold_users(self, item_idx: Tensor, x_uf_new: Tensor) -> Tensor:
        """Score (item, cold-start user) pairs for users with no learned ``v_u``.

        For a brand-new user never seen during training there is no learned
        latent vector -- treating that as ``v_u = 0`` and substituting into
        `score_batch` makes the two terms that depend on ``v_u`` vanish
        (``dot(v_u, v_i) = 0`` and ``dot(v_if[q], v_u) = 0``), leaving exactly
        the terms that depend only on the item, plus the one term that needs
        nothing but the caller-supplied feature vector::

            score(u_new, i) = w_i[i] + dot(x_if[i], w_if)
                            + sum_p( x_uf_new[p] * dot(v_uf[p], v_i[i]) )

        This is mathematically well-defined and requires no new weights --
        see ``docs/method.md``'s "Scoring a brand-new user" section. If
        `x_uf_new` is itself all zeros (no real features available either),
        this degrades further to a pure item-popularity score
        (``w_i[i] + dot(x_if[i], w_if)``), which is the least-informative but
        still well-defined fallback.

        :param item_idx: ``(B,)`` known item indices.
        :param x_uf_new: ``(B, P)`` ad-hoc user-feature rows for the
            cold-start users, aligned to `item_idx`; `P` must match
            `self.v_uf.shape[0]` (the user-feature column count the model was
            actually fit with).
        """
        v_i = self.v_i[item_idx]  # (B, F)
        x_if = self.x_if[item_idx]  # (B, Q)

        term1 = self.w_i[item_idx]
        user_feat_factor = x_uf_new @ self.v_uf  # (B, F)
        term3 = (user_feat_factor * v_i).sum(-1)
        term4 = x_if @ self.w_if

        return term1 + term3 + term4

    def all_item_scores_cold(self, x_uf_new: Tensor) -> Tensor:
        """Dense ``(B, num_items)`` score matrix for cold-start users (no learned ``v_u``).

        Same term subset as `score_cold_users` (no ``dot(v_u,v_i)``, no
        ``item-feature x v_u``), vectorized over every item at once -- the
        cold-start analog of `all_item_scores`, used by ``recommend()``.
        """
        term1 = self.w_i.unsqueeze(0)  # (1, I)
        user_feat_factor = x_uf_new @ self.v_uf  # (B, F)
        term3 = user_feat_factor @ self.v_i.t()  # (B, I)
        term4 = (self.x_if @ self.w_if).unsqueeze(0)  # (1, I)

        return term1 + term3 + term4

    def latent_item_representation(self) -> Tensor:
        """Item embeddings augmented by item-feature factors, for ``similar_items``."""
        return self.v_i + self.x_if @ self.v_if

    def latent_user_representation(self) -> Tensor:
        """User embeddings augmented by user-feature factors, for ``similar_users``."""
        return self.v_u + self.x_uf @ self.v_uf
