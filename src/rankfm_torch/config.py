"""Hyperparameter configuration for the RankFM model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

LossName = Literal["bpr", "warp"]
LearningSchedule = Literal["constant", "invscaling"]


@dataclass(frozen=True)
class RankFMConfig:
    """Hyperparameters for :class:`rankfm_torch.rankfm.RankFM`.

    Mirrors the constructor arguments of the original ``rankfm.RankFM`` class
    (``factors``, ``loss``, ``max_samples``, ``alpha``, ``beta``, ``sigma``,
    ``learning_rate``, ``learning_schedule``, ``learning_exponent``), plus new
    knobs required by the batched PyTorch implementation (``batch_size``,
    ``device``, ``seed``).
    """

    factors: int = 10
    loss: LossName = "bpr"
    max_samples: int = 10
    alpha: float = 0.01
    beta: float = 0.1
    sigma: float = 0.1
    learning_rate: float = 0.1
    learning_schedule: LearningSchedule = "constant"
    learning_exponent: float = 0.25
    batch_size: int = 1024
    device: str = "cpu"
    seed: int | None = None
    # streaming (out-of-core) training only: rows buffered for approximate
    # shuffling before batching (see rankfm_torch.streaming_training). Trades
    # memory for shuffle quality; ignored for in-memory DataFrame training.
    shuffle_buffer_size: int = 1_000_000
    # streaming training reads the on-disk source in chunks of this many rows
    # per read (feeds the shuffle buffer); ignored for in-memory training.
    stream_chunk_size: int = 100_000

    def __post_init__(self) -> None:
        if not (isinstance(self.factors, int) and self.factors >= 1):
            raise ValueError("[factors] must be a positive integer")
        if self.loss not in ("bpr", "warp"):
            raise ValueError("[loss] must be in ('bpr', 'warp')")
        if not (isinstance(self.max_samples, int) and self.max_samples > 0):
            raise ValueError("[max_samples] must be a positive integer")
        if not (isinstance(self.alpha, float) and self.alpha > 0.0):
            raise ValueError("[alpha] must be a positive float")
        if not (isinstance(self.beta, float) and self.beta > 0.0):
            raise ValueError("[beta] must be a positive float")
        if not (isinstance(self.sigma, float) and self.sigma > 0.0):
            raise ValueError("[sigma] must be a positive float")
        if not (isinstance(self.learning_rate, float) and self.learning_rate > 0.0):
            raise ValueError("[learning_rate] must be a positive float")
        if self.learning_schedule not in ("constant", "invscaling"):
            raise ValueError("[learning_schedule] must be in ('constant', 'invscaling')")
        if not (isinstance(self.learning_exponent, float) and self.learning_exponent > 0.0):
            raise ValueError("[learning_exponent] must be a positive float")
        if not (isinstance(self.batch_size, int) and self.batch_size >= 1):
            raise ValueError("[batch_size] must be a positive integer")
        if not (isinstance(self.shuffle_buffer_size, int) and self.shuffle_buffer_size >= 1):
            raise ValueError("[shuffle_buffer_size] must be a positive integer")
        if not (isinstance(self.stream_chunk_size, int) and self.stream_chunk_size >= 1):
            raise ValueError("[stream_chunk_size] must be a positive integer")
