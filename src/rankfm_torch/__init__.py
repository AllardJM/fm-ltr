"""rankfm-torch: a modern PyTorch reimplementation of rankfm.

Factorization Machines for implicit-feedback ranking, trained with batched
BPR/WARP loss (Adagrad by default; SGD and Adam selectable). See
`rankfm_torch.rankfm.RankFM` for the main estimator.
"""

from rankfm_torch.baselines import MostPopular, most_popular_items
from rankfm_torch.config import RankFMConfig
from rankfm_torch.data import (
    ChunkedFileSource,
    InMemorySource,
    InteractionBatch,
    InteractionsSource,
)
from rankfm_torch.inputs import items_by_user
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
    "MostPopular",
    "most_popular_items",
    "items_by_user",
    "InMemorySource",
    "ChunkedFileSource",
    "InteractionBatch",
    "InteractionsSource",
    "split_by_time",
    "split_by_time_streaming",
    "split_leave_last_n",
    "split_leave_last_n_streaming",
]
