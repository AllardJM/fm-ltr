"""Training loop: batched BPR/WARP training over a `Dataset`."""

from __future__ import annotations

import torch

from rankfm_torch.config import RankFMConfig
from rankfm_torch.dataset import Dataset
from rankfm_torch.losses import pairwise_batch_loss
from rankfm_torch.model import RankFMModule
from rankfm_torch.sampling import sample_negatives


def train_step(
    model: RankFMModule,
    optimizer: torch.optim.Optimizer,
    user_idx: torch.Tensor,
    pos_item_idx: torch.Tensor,
    sample_weight: torch.Tensor,
    observed_keys: torch.Tensor,
    num_candidates: int,
    generator: torch.Generator,
    alpha: float,
    beta: float,
) -> float:
    """One sample-negatives → loss → backprop → step for a single batch.

    Shared by the in-memory `Trainer` and the out-of-core `StreamingTrainer`
    so the two never drift. `observed_keys` is the sorted exclusion set to
    avoid when sampling negatives -- the global set for in-memory training, or
    just the current batch's positives for streaming (per-batch exclusion).
    Returns the batch's per-sample mean loss (already mean-reduced by
    `pairwise_batch_loss`); callers weight it by batch size for the epoch mean.
    """
    negatives = sample_negatives(
        user_idx=user_idx,
        num_items=model.num_items,
        observed_keys=observed_keys,
        num_candidates=num_candidates,
        generator=generator,
    )
    optimizer.zero_grad()
    loss = pairwise_batch_loss(
        model, user_idx, pos_item_idx, sample_weight, negatives, alpha, beta
    )
    loss.backward()  # type: ignore[no-untyped-call]  # torch stub gap
    optimizer.step()
    return float(loss.detach())


def learning_rate_for_epoch(config: RankFMConfig, epoch: int) -> float:
    """Per-epoch learning rate under the configured schedule (shared by both trainers)."""
    base = config.effective_learning_rate
    if config.learning_schedule == "constant":
        return base
    return float(base / (epoch + 1) ** config.learning_exponent)


def build_optimizer(model: RankFMModule, config: RankFMConfig) -> torch.optim.Optimizer:
    """The torch optimizer named by `config.optimizer` (shared by both trainers).

    All three get the regularization penalty through the loss (see
    `pairwise_batch_loss`), never through the optimizer's own `weight_decay`,
    so only parameters a batch actually touched are penalized.

    * ``"adagrad"`` (default): each parameter's step is divided by the root of
      its own accumulated squared gradients. A parameter the batch didn't touch
      has a zero gradient and does not move, and a rarely-touched one keeps a
      large step -- which is what user/item embeddings need, since under a
      mean-reduced batch loss plain SGD scales their updates by
      ``learning_rate / batch_size``.
    * ``"sgd"``: ``torch.optim.SGD(momentum=0.0)``, reproducing the original's
      manual no-momentum update (``w += eta * (grad - 2*alpha*w)``).
    * ``"adam"``: adaptive like Adagrad, plus momentum -- so a parameter keeps
      drifting for a few steps after the last batch that touched it.

    `RankFM` builds this once, at the first fit, and hands the same optimizer
    to every later `fit_partial`, so Adagrad's and Adam's accumulated state
    carries across calls; `save`/`load` persist it too.
    """
    lr = config.effective_learning_rate
    if config.optimizer == "adagrad":
        return torch.optim.Adagrad(model.parameters(), lr=lr)
    if config.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr)
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.0)


def assert_params_finite(model: RankFMModule) -> None:
    """Mirrors the original's post-epoch `assert_finite` guard (`_rankfm.pyx:329`)."""
    for name, param in model.named_parameters():
        if not torch.isfinite(param).all():
            raise FloatingPointError(
                f"model weights [{name}] are not finite - try decreasing feature/"
                "sample_weight magnitudes"
            )


class Trainer:
    """Runs epochs of batched BPR/WARP training for a `RankFMModule`.

    The optimizer comes from `build_optimizer` (``config.optimizer``; Adagrad
    by default). With ``optimizer="sgd"`` this is the original's update rule:
    it performs no-momentum manual gradient-descent updates
    (``w += eta * (grad - 2*alpha*w)``), which vanilla SGD with a per-epoch
    learning rate reproduces once the loss includes the regularization penalty
    and uses mean (not sum) reduction over the batch (see
    `rankfm_torch.losses.pairwise_batch_loss`).
    """

    def __init__(
        self,
        model: RankFMModule,
        dataset: Dataset,
        config: RankFMConfig,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        self.model = model
        self.config = config
        self.device = torch.device(config.device)

        self.user_idx = torch.from_numpy(dataset.user_idx).long().to(self.device)
        self.item_idx = torch.from_numpy(dataset.item_idx).long().to(self.device)
        self.sample_weight = torch.from_numpy(dataset.sample_weight).to(self.device)
        self.observed_keys = torch.from_numpy(dataset.observed.keys).long().to(self.device)

        self.num_candidates = 1 if config.loss == "bpr" else config.max_samples

        self.generator = torch.Generator(device=self.device)
        if config.seed is not None:
            self.generator.manual_seed(config.seed)

        # reuse the caller's optimizer (and its accumulated state) when given one
        self.optimizer = optimizer if optimizer is not None else build_optimizer(model, config)

    def _learning_rate(self, epoch: int) -> float:
        return learning_rate_for_epoch(self.config, epoch)

    def run(self, epochs: int, verbose: bool = False) -> None:
        num_rows = self.user_idx.shape[0]
        if num_rows == 0:
            return

        for epoch in range(epochs):
            eta = self._learning_rate(epoch)
            for group in self.optimizer.param_groups:
                group["lr"] = eta

            perm = torch.randperm(num_rows, generator=self.generator, device=self.device)
            weighted_loss_total = 0.0

            for start in range(0, num_rows, self.config.batch_size):
                batch_idx = perm[start : start + self.config.batch_size]
                u = self.user_idx[batch_idx]
                i = self.item_idx[batch_idx]
                sw = self.sample_weight[batch_idx]

                # `loss` is already a per-sample mean (see pairwise_batch_loss);
                # weight by batch size to get a correct overall per-epoch mean
                batch_loss = train_step(
                    self.model,
                    self.optimizer,
                    u,
                    i,
                    sw,
                    self.observed_keys,
                    self.num_candidates,
                    self.generator,
                    self.config.alpha,
                    self.config.beta,
                )
                weighted_loss_total += batch_loss * len(batch_idx)

            assert_params_finite(self.model)
            if verbose:
                mean_loss = weighted_loss_total / num_rows
                print(f"\ntraining epoch: {epoch}")
                print(f"penalized log-likelihood (approx, per-sample mean): {round(-mean_loss, 4)}")
