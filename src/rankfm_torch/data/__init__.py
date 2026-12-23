"""Interaction data backends: in-memory and chunked-from-disk (parquet/csv, sharded)."""

from rankfm_torch.data.in_memory import InMemorySource
from rankfm_torch.data.protocol import InteractionBatch, InteractionsSource
from rankfm_torch.data.streaming import ChunkedFileSource

__all__ = [
    "InMemorySource",
    "InteractionBatch",
    "InteractionsSource",
    "ChunkedFileSource",
]
