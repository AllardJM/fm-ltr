"""Bidirectional mapping between raw user/item identifiers and dense zero-based indices."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class IdIndex:
    """Maps arbitrary hashable identifiers (ints or strings) to zero-based indices.

    Position ``i`` in :attr:`ids` corresponds to index ``i``. Matches the
    original rankfm semantics of ``pd.Series(np.sort(np.unique(ids)))``: the
    assignment is deterministic from the id *values* themselves, not from the
    order in which they were first observed.
    """

    ids: np.ndarray
    _id_to_index: dict[Any, int] = field(init=False, repr=False, compare=False)
    _pd_index: pd.Index = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._id_to_index = {raw_id: i for i, raw_id in enumerate(self.ids.tolist())}
        self._pd_index = pd.Index(self.ids)

    @classmethod
    def from_ids(cls, ids: Any) -> IdIndex:
        """Build an index over the sorted set of unique values found in ``ids``."""
        unique_ids = pd.unique(pd.Series(ids).to_numpy())
        unique_ids = np.sort(unique_ids)
        return cls(ids=unique_ids)

    @classmethod
    def union(cls, first: IdIndex, new_ids: Any) -> IdIndex:
        """Build a new index that is the sorted union of ``first`` and ``new_ids``."""
        combined = np.concatenate([first.ids, pd.unique(pd.Series(new_ids).to_numpy())])
        unique_ids = np.sort(pd.unique(combined))
        return cls(ids=unique_ids)

    def __len__(self) -> int:
        return len(self.ids)

    def to_index(self, ids: Any) -> np.ndarray:
        """Map raw ids to float indices; unknown ids become ``NaN``.

        Vectorized via ``pd.Index.get_indexer`` (C-speed, -1 for missing) rather
        than a per-id Python-dict comprehension -- streaming training maps ids to
        indices for every chunk of every epoch, so this hot path matters.
        """
        # get_indexer accepts any array-like at runtime; pandas-stubs types it as Index
        positions = self._lookup_index().get_indexer(np.asarray(ids))  # type: ignore[arg-type]
        out = positions.astype(np.float64)
        out[positions < 0] = np.nan
        return out

    def _lookup_index(self) -> pd.Index:
        # rebuilt lazily if absent (e.g. restored from an older pickle that
        # predates this cached field); pd.Index is itself picklable otherwise.
        idx = getattr(self, "_pd_index", None)
        if idx is None:
            idx = pd.Index(self.ids)
            self._pd_index = idx
        return idx

    def to_id(self, indices: np.ndarray) -> np.ndarray:
        """Map (possibly ``NaN``) float/int indices back to raw ids."""
        indices = np.asarray(indices)
        out = np.full(indices.shape, np.nan, dtype=object)
        finite = ~np.isnan(indices.astype(np.float64))
        out[finite] = self.ids[indices[finite].astype(np.int64)]
        return out

    def contains(self, ids: Any) -> np.ndarray:
        """Return a boolean mask of which of ``ids`` are present in this index."""
        return np.array([raw_id in self._id_to_index for raw_id in np.asarray(ids).tolist()])

    def get_index(self, raw_id: Any) -> int | None:
        """Return the zero-based index for a single raw id, or ``None`` if not found."""
        return self._id_to_index.get(raw_id)
