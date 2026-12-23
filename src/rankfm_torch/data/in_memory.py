"""In-memory interactions source: the original rankfm's only supported mode."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from rankfm_torch.data.protocol import InteractionBatch


def get_data(obj: Any) -> np.ndarray:
    """Extract the underlying ndarray from a DataFrame/Series/ndarray.

    Equivalent to the original rankfm.utils.get_data helper.
    """
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        return obj.to_numpy()
    if isinstance(obj, np.ndarray):
        return obj
    raise TypeError("input data must be a pd.DataFrame/pd.Series or np.ndarray")


@dataclass
class InMemorySource:
    """Holds the full set of (user_id, item_id[, sample_weight]) rows in memory."""

    user_id: np.ndarray
    item_id: np.ndarray
    sample_weight: np.ndarray | None = None

    @classmethod
    def from_interactions(
        cls, interactions: Any, sample_weight: Any | None = None
    ) -> InMemorySource:
        data = get_data(interactions)
        if data.ndim != 2 or data.shape[1] != 2:
            raise AssertionError("[interactions] should be: [user_id, item_id]")
        user_id = data[:, 0]
        item_id = data[:, 1]

        sw: np.ndarray | None = None
        if sample_weight is not None:
            sw = get_data(sample_weight).astype(np.float32).reshape(-1)
            if len(sw) != len(user_id):
                raise AssertionError(
                    "[sample_weight] must have the same length as [interactions]"
                )
        return cls(user_id=user_id, item_id=item_id, sample_weight=sw)

    def __len__(self) -> int:
        return len(self.user_id)

    def iter_chunks(self, chunk_size: int | None = None) -> Iterator[InteractionBatch]:
        n = len(self)
        if chunk_size is None or chunk_size >= n:
            yield InteractionBatch(
                user_id=self.user_id, item_id=self.item_id, sample_weight=self.sample_weight
            )
            return
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            sw_chunk = self.sample_weight[start:end] if self.sample_weight is not None else None
            yield InteractionBatch(
                user_id=self.user_id[start:end],
                item_id=self.item_id[start:end],
                sample_weight=sw_chunk,
            )
