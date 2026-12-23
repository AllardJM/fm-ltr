"""rankfm-torch: a modern PyTorch reimplementation of rankfm.

Factorization Machines for implicit-feedback ranking, trained with batched
BPR/WARP loss via SGD. See `rankfm_torch.rankfm.RankFM` for the main estimator.
"""

from rankfm_torch.config import RankFMConfig
from rankfm_torch.data import (
    ChunkedFileSource,
    InMemorySource,
    InteractionBatch,
    InteractionsSource,
)
from rankfm_torch.rankfm import RankFM
from rankfm_torch.splitting import (
    split_by_time,
    split_by_time_streaming,
    split_leave_last_n,
    split_leave_last_n_streaming,
)

__all__ = [
    "RankFM",
    "RankFMConfig",
    "InMemorySource",
    "ChunkedFileSource",
    "InteractionBatch",
    "InteractionsSource",
    "split_by_time",
    "split_by_time_streaming",
    "split_leave_last_n",
    "split_leave_last_n_streaming",
]
