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

        Replaces the original's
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

    def item_terms(
        self, x_if: Tensor | None = None, num_new: int = 0
    ) -> tuple[Tensor, Tensor, Tensor]:
        """The item side of the score, split into the three parts inference needs.

        Rewriting the scoring equation with the user and item sides separated::

            score(u,i) = bias[i] + dot(v_u[u] + x_uf[u] @ v_uf, latent[i])
                                 + dot(v_u[u], factor[i])

            bias[i]   = w_i[i] + dot(x_if[i], w_if)
            latent[i] = v_i[i]
            factor[i] = x_if[i] @ v_if

        An item the model never trained on has no learned ``w_i`` or ``v_i``;
        treating both as zero leaves ``dot(x_if, w_if) + dot(v_u, x_if @ v_if)``,
        a score from its features alone. That is the item-side mirror of
        scoring a brand-new user (see `user_terms`).

        :param x_if: ``(num_items + num_new, Q)`` feature rows to use in place
            of the stored buffer: the first ``num_items`` rows for the known
            items (possibly with some rows overridden), then one row per new
            item. ``None`` uses the stored values.
        :param num_new: how many trailing rows of `x_if` are new items.
        :return: ``(bias, latent, factor)`` over ``num_items + num_new`` items.
        """
        x = self.x_if if x_if is None else x_if
        bias = x @ self.w_if
        latent = self.v_i
        if num_new:
            bias = bias + torch.cat([self.w_i, self.w_i.new_zeros(num_new)])
            latent = torch.cat([latent, latent.new_zeros(num_new, self.factors)])
        else:
            bias = bias + self.w_i
        return bias, latent, x @ self.v_if

    def user_terms(self, user_idx: Tensor, known: Tensor, x_uf: Tensor) -> tuple[Tensor, Tensor]:
        """The user side of the score: ``(v_u + x_uf @ v_uf, v_u)`` per user.

        For a user the model never trained on there is no learned ``v_u``;
        it is taken as zero, which makes the two terms that depend on it
        vanish and leaves ``w_i + dot(x_if, w_if) + dot(x_uf @ v_uf, v_i)``.
        See ``docs/method.md``'s "Scoring a brand-new user" section.

        :param user_idx: ``(B,)`` user indices; any valid index for unknown users.
        :param known: ``(B,)`` bool, False where the user has no learned ``v_u``.
        :param x_uf: ``(B, P)`` feature rows to use for these users.
        """
        latent = self.v_u[user_idx] * known.unsqueeze(-1).to(self.v_u.dtype)
        return latent + x_uf @ self.v_uf, latent

    @staticmethod
    def pair_scores(
        user_full: Tensor, user_latent: Tensor, bias: Tensor, latent: Tensor, factor: Tensor
    ) -> Tensor:
        """Scores for aligned (user row, item row) pairs built from `user_terms`/`item_terms`."""
        return bias + (user_full * latent).sum(-1) + (user_latent * factor).sum(-1)

    @staticmethod
    def matrix_scores(
        user_full: Tensor, user_latent: Tensor, bias: Tensor, latent: Tensor, factor: Tensor
    ) -> Tensor:
        """Dense ``(users, items)`` score matrix from `user_terms`/`item_terms`."""
        return bias.unsqueeze(0) + user_full @ latent.t() + user_latent @ factor.t()

    def latent_item_representation(self) -> Tensor:
        """Item embeddings augmented by item-feature factors, for ``similar_items``."""
        return self.v_i + self.x_if @ self.v_if

    def latent_user_representation(self) -> Tensor:
        """User embeddings augmented by user-feature factors, for ``similar_users``."""
        return self.v_u + self.x_uf @ self.v_uf
