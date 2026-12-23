"""Common interface for interaction data sources (in-memory or chunked-from-disk)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass
class InteractionBatch:
    """One chunk of raw (unmapped) user/item interaction data."""

    user_id: np.ndarray
    item_id: np.ndarray
    sample_weight: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.user_id)


@runtime_checkable
class InteractionsSource(Protocol):
    """Protocol implemented by both in-memory and streaming/chunked data backends.

    All downstream code (ID indexing, observed-item construction, training) is
    written only against this Protocol, so it works identically whether the
    underlying data lives fully in RAM or is streamed in chunks from disk.
    """

    def iter_chunks(self, chunk_size: int | None = None) -> Iterator[InteractionBatch]:
        """Yield the interaction data as one or more `InteractionBatch` chunks."""
        ...

    def __len__(self) -> int:
        """Total number of interaction rows (may require a full pass to compute)."""
        ...
