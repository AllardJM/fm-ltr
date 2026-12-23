"""Backend-agnostic construction of the ID index / observed-items exclusion set / training
arrays from any `InteractionsSource` (in-memory or chunked-from-disk, single file or sharded).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from rankfm_torch.data.protocol import InteractionsSource
from rankfm_torch.indexing import IdIndex
from rankfm_torch.observed import ObservedItems


@dataclass
class MappedInteractions:
    """Result of mapping a raw source through existing indices, with drop diagnostics."""

    user_idx: np.ndarray
    item_idx: np.ndarray
    sample_weight: np.ndarray
    dropped_user_ids: np.ndarray  # distinct raw user ids not in user_index
    dropped_item_ids: np.ndarray  # distinct raw item ids not in item_index
    dropped_rows: int  # total rows discarded (unknown user OR item)


def map_source(
    source: InteractionsSource, user_index: IdIndex, item_index: IdIndex
) -> MappedInteractions:
    """Map every batch of `source` through existing indices, dropping unknown ids.

    Also reports the distinct raw ids that were dropped so callers (notably
    `RankFM.fit_partial`) can surface them, since a `fit_partial` cannot
    introduce ids that weren't present at the first `fit()`.
    """
    user_chunks: list[np.ndarray] = []
    item_chunks: list[np.ndarray] = []
    weight_chunks: list[np.ndarray] = []
    dropped_user_chunks: list[np.ndarray] = []
    dropped_item_chunks: list[np.ndarray] = []
    dropped_rows = 0
    for batch in source.iter_chunks():
        u = user_index.to_index(batch.user_id)
        i = item_index.to_index(batch.item_id)
        unknown_user = np.isnan(u)
        unknown_item = np.isnan(i)
        valid = ~(unknown_user | unknown_item)
        dropped_rows += int((~valid).sum())
        if unknown_user.any():
            dropped_user_chunks.append(np.asarray(batch.user_id)[unknown_user])
        if unknown_item.any():
            dropped_item_chunks.append(np.asarray(batch.item_id)[unknown_item])
        weights = (
            batch.sample_weight[valid].astype(np.float32)
            if batch.sample_weight is not None
            else np.ones(int(valid.sum()), dtype=np.float32)
        )
        user_chunks.append(u[valid].astype(np.int32))
        item_chunks.append(i[valid].astype(np.int32))
        weight_chunks.append(weights)

    user_idx = np.concatenate(user_chunks) if user_chunks else np.array([], dtype=np.int32)
    item_idx = np.concatenate(item_chunks) if item_chunks else np.array([], dtype=np.int32)
    sample_weight = (
        np.concatenate(weight_chunks) if weight_chunks else np.array([], dtype=np.float32)
    )
    dropped_user_ids = (
        pd.unique(np.concatenate(dropped_user_chunks))
        if dropped_user_chunks
        else np.array([], dtype=object)
    )
    dropped_item_ids = (
        pd.unique(np.concatenate(dropped_item_chunks))
        if dropped_item_chunks
        else np.array([], dtype=object)
    )
    return MappedInteractions(
        user_idx=user_idx,
        item_idx=item_idx,
        sample_weight=sample_weight,
        dropped_user_ids=dropped_user_ids,
        dropped_item_ids=dropped_item_ids,
        dropped_rows=dropped_rows,
    )


def _mapped_arrays(
    source: InteractionsSource, user_index: IdIndex, item_index: IdIndex
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map every batch of `source` through existing indices, dropping unknown ids."""
    mapped = map_source(source, user_index, item_index)
    return mapped.user_idx, mapped.item_idx, mapped.sample_weight


@dataclass
class Dataset:
    """The fully-indexed, training-ready representation of an interactions source.

    Built in two passes over `InteractionsSource.iter_chunks()`, working
    identically whether the underlying data is in memory or streamed from disk:

    1. accumulate the sorted-unique user/item ID index (`IdIndex`)
    2. map every row through that index (dropping unknown ids) and build the
       observed-items exclusion set (`ObservedItems`) used for negative sampling
    """

    user_index: IdIndex
    item_index: IdIndex
    user_idx: np.ndarray
    item_idx: np.ndarray
    sample_weight: np.ndarray
    observed: ObservedItems

    @staticmethod
    def build_indices(source: InteractionsSource) -> tuple[IdIndex, IdIndex]:
        """One streaming pass over `source` to build the user/item id indices.

        This is `build`'s pass 1 in isolation: it accumulates only the
        sorted-unique ids (memory O(distinct entities), independent of the row
        count), so it works out-of-core. Used by streaming training, which needs
        the indices but never materializes the interaction rows or observed set.
        """
        user_id_chunks: list[np.ndarray] = []
        item_id_chunks: list[np.ndarray] = []
        for batch in source.iter_chunks():
            user_id_chunks.append(np.asarray(pd.unique(pd.Series(batch.user_id))))
            item_id_chunks.append(np.asarray(pd.unique(pd.Series(batch.item_id))))
        user_index = IdIndex.from_ids(np.concatenate(user_id_chunks))
        item_index = IdIndex.from_ids(np.concatenate(item_id_chunks))
        return user_index, item_index

    @classmethod
    def build(cls, source: InteractionsSource) -> Dataset:
        user_index, item_index = cls.build_indices(source)

        user_idx, item_idx, sample_weight = _mapped_arrays(source, user_index, item_index)
        observed = ObservedItems.build(user_idx, item_idx, num_items=len(item_index))
        return cls(
            user_index=user_index,
            item_index=item_index,
            user_idx=user_idx,
            item_idx=item_idx,
            sample_weight=sample_weight,
            observed=observed,
        )

    @classmethod
    def index_only(cls, user_index: IdIndex, item_index: IdIndex) -> Dataset:
        """Build a Dataset carrying only the id indices, with empty training state.

        Used when reloading a slim checkpoint (`RankFM.load`): the per-interaction
        training rows and the observed-items exclusion set are deliberately not
        persisted, so a reloaded model starts with an empty negative-sampling
        history that accumulates only from post-reload `fit_partial` calls. Read
        paths (`predict`/`recommend`/`similar_*`) only need `user_index`/`item_index`.
        """
        empty_i32 = np.array([], dtype=np.int32)
        return cls(
            user_index=user_index,
            item_index=item_index,
            user_idx=empty_i32,
            item_idx=empty_i32,
            sample_weight=np.array([], dtype=np.float32),
            observed=ObservedItems(keys=np.array([], dtype=np.int64), num_items=len(item_index)),
        )

    def with_new_batch(self, source: InteractionsSource) -> tuple[Dataset, MappedInteractions]:
        """`fit_partial` mapping: replace training rows with this batch, union observed.

        Like :meth:`extend`, but returns the drop diagnostics alongside the new
        Dataset so the caller can report ids that couldn't be mapped (they weren't
        present at the first `fit()` and cannot be added). Works uniformly whether
        the current Dataset has real history (in-memory) or is index-only (reloaded).
        """
        mapped = map_source(source, self.user_index, self.item_index)
        observed = self.observed.extend(mapped.user_idx, mapped.item_idx)
        new_dataset = Dataset(
            user_index=self.user_index,
            item_index=self.item_index,
            user_idx=mapped.user_idx,
            item_idx=mapped.item_idx,
            sample_weight=mapped.sample_weight,
            observed=observed,
        )
        return new_dataset, mapped

    def extend(self, source: InteractionsSource) -> Dataset:
        """Apply `fit_partial` semantics for a new batch of interactions.

        Matches the original's `_init_interactions` exactly (rankfm.py lines
        150-176): the training rows (`user_idx`/`item_idx`/`sample_weight`) are
        *replaced* with just this new batch (mapped through the existing,
        unchanged `IdIndex`; unknown ids are dropped), while the observed-items
        exclusion set is *extended* (unioned), not replaced, so that negative
        sampling continues to avoid every item a user has ever interacted with,
        not just the items in this latest batch.
        """
        user_idx, item_idx, sample_weight = _mapped_arrays(source, self.user_index, self.item_index)
        observed = self.observed.extend(user_idx, item_idx)
        return Dataset(
            user_index=self.user_index,
            item_index=self.item_index,
            user_idx=user_idx,
            item_idx=item_idx,
            sample_weight=sample_weight,
            observed=observed,
        )

    def __len__(self) -> int:
        return len(self.user_idx)
