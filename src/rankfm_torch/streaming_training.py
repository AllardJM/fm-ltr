"""Out-of-core (streaming) training: fit over an on-disk source without
materializing the interaction rows or a global observed-items set in memory.

The in-memory :class:`rankfm_torch.training.Trainer` moves the entire mapped
interaction set (and the global observed-items exclusion array) onto the device
up front. That doesn't scale past RAM/VRAM. This module streams interactions in
chunks straight off disk, maps ids to dense indices per chunk, shuffles through
a bounded buffer, and -- crucially -- uses **per-batch** negative-sample
exclusion (only the positives present in the current batch), so training memory
is O(batch + shuffle buffer) rather than O(distinct interactions). See the
project plan's "Phase E" and ``docs/method.md`` for the accepted tradeoff (a
user's positive that lands in a different batch can be sampled as a negative).
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch
from torch import Tensor

from rankfm_torch.config import RankFMConfig
from rankfm_torch.data.protocol import InteractionBatch, InteractionsSource
from rankfm_torch.indexing import IdIndex
from rankfm_torch.model import RankFMModule
from rankfm_torch.training import (
    assert_params_finite,
    build_optimizer,
    learning_rate_for_epoch,
    train_step,
)

Batch = tuple[Tensor, Tensor, Tensor]


class StreamingBatchLoader:
    """Yields device-tensor training batches from an on-disk source, epoch by epoch.

    Each epoch re-reads the source in chunks, maps raw ids through the fixed
    indices (dropping unknown ids), and feeds a bounded shuffle buffer. When the
    buffer fills, it is permuted and its full batches are emitted while a
    carryover tail is retained to mix with later chunks -- an approximate
    shuffle whose quality is set by ``shuffle_buffer_size`` (memory for shuffle
    quality). This is coarser than the in-memory ``randperm`` and documented as
    such.
    """

    def __init__(
        self,
        source: InteractionsSource,
        user_index: IdIndex,
        item_index: IdIndex,
        config: RankFMConfig,
        device: torch.device,
    ) -> None:
        self.source = source
        self.user_index = user_index
        self.item_index = item_index
        self.config = config
        self.device = device

    def _map_batch(self, batch: InteractionBatch) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map one raw chunk to dense int64 indices + float32 weights, dropping unknown ids."""
        u = self.user_index.to_index(batch.user_id)
        i = self.item_index.to_index(batch.item_id)
        valid = ~(np.isnan(u) | np.isnan(i))
        if batch.sample_weight is not None:
            w = batch.sample_weight[valid].astype(np.float32)
        else:
            w = np.ones(int(valid.sum()), dtype=np.float32)
        return u[valid].astype(np.int64), i[valid].astype(np.int64), w

    def _emit_full_batches(
        self, u: np.ndarray, i: np.ndarray, w: np.ndarray
    ) -> Iterator[Batch]:
        bs = self.config.batch_size
        for start in range(0, len(u), bs):
            sl = slice(start, start + bs)
            yield (
                torch.as_tensor(u[sl], dtype=torch.long, device=self.device),
                torch.as_tensor(i[sl], dtype=torch.long, device=self.device),
                torch.as_tensor(w[sl], dtype=torch.float32, device=self.device),
            )

    def iter_epoch(self, epoch: int) -> Iterator[Batch]:
        """Iterate one epoch's batches (device tensors) with approximate shuffling."""
        seed = None if self.config.seed is None else self.config.seed + epoch
        rng = np.random.default_rng(seed)
        capacity = self.config.shuffle_buffer_size
        bs = self.config.batch_size

        buf_u = np.empty(0, dtype=np.int64)
        buf_i = np.empty(0, dtype=np.int64)
        buf_w = np.empty(0, dtype=np.float32)

        for batch in self.source.iter_chunks(self.config.stream_chunk_size):
            u, i, w = self._map_batch(batch)
            if len(u) == 0:
                continue
            buf_u = np.concatenate([buf_u, u])
            buf_i = np.concatenate([buf_i, i])
            buf_w = np.concatenate([buf_w, w])

            if len(buf_u) >= capacity:
                perm = rng.permutation(len(buf_u))
                buf_u, buf_i, buf_w = buf_u[perm], buf_i[perm], buf_w[perm]
                # emit whole batches, keep a carryover tail (~half the buffer) so
                # rows keep mixing with chunks that arrive later
                keep = capacity // 2
                emit = ((len(buf_u) - keep) // bs) * bs
                if emit > 0:
                    yield from self._emit_full_batches(buf_u[:emit], buf_i[:emit], buf_w[:emit])
                    buf_u, buf_i, buf_w = buf_u[emit:], buf_i[emit:], buf_w[emit:]

        # flush whatever remains (final partial batch is fine -- loss is mean-reduced)
        if len(buf_u) > 0:
            perm = rng.permutation(len(buf_u))
            yield from self._emit_full_batches(buf_u[perm], buf_i[perm], buf_w[perm])


class StreamingTrainer:
    """Runs batched BPR/WARP training over a `StreamingBatchLoader` (out-of-core).

    Uses the same optimizer, loss, and per-batch step (`train_step`) as the
    in-memory `Trainer`, so training math is identical -- only the data feeding
    and the per-batch (rather than global) negative-exclusion set differ.
    """

    def __init__(
        self,
        model: RankFMModule,
        source: InteractionsSource,
        user_index: IdIndex,
        item_index: IdIndex,
        config: RankFMConfig,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        self.model = model
        self.config = config
        self.device = torch.device(config.device)
        self.loader = StreamingBatchLoader(source, user_index, item_index, config, self.device)
        self.num_candidates = 1 if config.loss == "bpr" else config.max_samples

        self.generator = torch.Generator(device=self.device)
        if config.seed is not None:
            self.generator.manual_seed(config.seed)

        # reuse the caller's optimizer (and its accumulated state) when given one
        self.optimizer = optimizer if optimizer is not None else build_optimizer(model, config)

    def _per_batch_observed(self, user_idx: Tensor, item_idx: Tensor) -> Tensor:
        """Sorted `user*num_items + item` keys for this batch's positives only.

        This is the per-batch exclusion set handed to `sample_negatives`: a drawn
        negative is rejected only if it matches a positive present in the current
        batch (see module docstring for the accepted tradeoff).
        """
        keys = user_idx * self.model.num_items + item_idx
        return torch.sort(keys).values

    def run(self, epochs: int, verbose: bool = False) -> None:
        for epoch in range(epochs):
            eta = learning_rate_for_epoch(self.config, epoch)
            for group in self.optimizer.param_groups:
                group["lr"] = eta

            weighted_loss_total = 0.0
            num_rows = 0
            for u, i, sw in self.loader.iter_epoch(epoch):
                observed_keys = self._per_batch_observed(u, i)
                batch_loss = train_step(
                    self.model,
                    self.optimizer,
                    u,
                    i,
                    sw,
                    observed_keys,
                    self.num_candidates,
                    self.generator,
                    self.config.alpha,
                    self.config.beta,
                )
                weighted_loss_total += batch_loss * len(u)
                num_rows += len(u)

            if num_rows == 0:
                return
            assert_params_finite(self.model)
            if verbose:
                mean_loss = weighted_loss_total / num_rows
                print(f"\ntraining epoch: {epoch}")
                print(f"penalized log-likelihood (approx, per-sample mean): {round(-mean_loss, 4)}")
