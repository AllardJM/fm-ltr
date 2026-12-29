"""High-level `RankFM` estimator: mirrors the original rankfm.RankFM public API."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch

from rankfm_torch.config import RankFMConfig
from rankfm_torch.data.in_memory import InMemorySource
from rankfm_torch.data.protocol import InteractionsSource
from rankfm_torch.data.streaming import ChunkedFileSource, FileFormat
from rankfm_torch.dataset import Dataset, MappedInteractions
from rankfm_torch.features import FeatureTable, ad_hoc_feature_table, update_feature_rows
from rankfm_torch.indexing import IdIndex
from rankfm_torch.inputs import explode_lists, split_user_table
from rankfm_torch.model import RankFMModule
from rankfm_torch.splitting import _write_shard
from rankfm_torch.streaming_training import StreamingTrainer
from rankfm_torch.training import Trainer, build_optimizer

ColdStart = Literal["nan", "drop"]

# default batch sizes when recommend()/score() write to output_path and the
# caller didn't set user_batch_size
_DEFAULT_RECOMMEND_USER_BATCH = 10_000
_DEFAULT_SCORE_USER_BATCH = 10_000

# Bump when the checkpoint dict's structure changes, so `load` can fail with a
# clear error on an old/incompatible file instead of a cryptic KeyError or
# shape mismatch.
#   v2: slim checkpoint -- interaction rows + observed set no longer persisted;
#       user_index/item_index saved directly instead of the full Dataset.
_CHECKPOINT_VERSION = 2


@dataclass
class _Inference:
    """What one `score`/`recommend` call works from, after applying call-time features.

    `item_index` covers the trained items followed by any new ones supplied via
    `item_features`; `bias`/`latent`/`factor` are `RankFMModule.item_terms` over
    that same set. `uf_ids`/`uf_values` hold the call's `user_features` rows.
    """

    item_index: IdIndex
    bias: torch.Tensor
    latent: torch.Tensor
    factor: torch.Tensor
    uf_ids: pd.Index | None
    uf_values: np.ndarray | None


class RankFM:
    """Factorization Machines for ranking problems with implicit feedback data.

    A PyTorch-batched reimplementation of the original ``rankfm.RankFM``,
    keeping its training API (`fit`, `fit_partial`) and `similar_items` /
    `similar_users`, with inference through `score` and `recommend`. One
    notable quirk is kept: `fit_partial` on an already-fit model does not accept
    new user/item ids -- the ID index is
    built once, on the first `fit()` call, and later batches are mapped
    through it with unknown ids dropped and reported (see
        `rankfm_torch.dataset.Dataset.with_new_batch`).
    """

    def __init__(self, config: RankFMConfig | None = None, **overrides: Any) -> None:
        if config is None:
            config = RankFMConfig(**overrides)
        elif overrides:
            raise TypeError("pass either a RankFMConfig or keyword overrides, not both")
        self.config = config
        self.device = torch.device(config.device)
        self._reset_state()

    # ------------------------------------------------------------------
    # private helpers
    # ------------------------------------------------------------------

    def _reset_state(self) -> None:
        self.dataset: Dataset | None = None
        self.model: RankFMModule | None = None
        # built with the model at the first fit and reused by every later
        # fit_partial, so Adagrad/Adam history carries across calls (and
        # through save/load); a fresh fit() resets it along with the weights
        self.optimizer: torch.optim.Optimizer | None = None
        self.user_features_supplied = False
        self.item_features_supplied = False
        self._user_feature_columns: int | None = None
        self._item_feature_columns: int | None = None
        self.is_fit = False

    def _as_source(self, interactions: Any, sample_weight: Any | None) -> InteractionsSource:
        if isinstance(interactions, InteractionsSource):
            return interactions
        return InMemorySource.from_interactions(interactions, sample_weight)

    def _build_feature_table(
        self, features: Any, dataset: Dataset, entity_name: str
    ) -> tuple[FeatureTable, bool]:
        index = dataset.user_index if entity_name == "user" else dataset.item_index
        if features is not None:
            return FeatureTable.from_source(features, index, entity_name), True
        return FeatureTable.empty(len(index)), False

    def _init_first_fit(self, dataset: Dataset, user_features: Any, item_features: Any) -> None:
        """Build the feature tables + model and record the first-fit schema.

        Shared by the in-memory and streaming first-`fit()` paths; `dataset`
        supplies the (already built) user/item indices -- for streaming it's an
        index-only Dataset (no interaction rows), which is all model init needs.
        """
        user_feat_table, user_features_supplied = self._build_feature_table(
            user_features, dataset, "user"
        )
        item_feat_table, item_features_supplied = self._build_feature_table(
            item_features, dataset, "item"
        )
        model = RankFMModule(
            num_users=len(dataset.user_index),
            num_items=len(dataset.item_index),
            factors=self.config.factors,
            sigma=self.config.sigma,
            alpha=self.config.alpha,
            beta=self.config.beta,
            x_uf=torch.from_numpy(user_feat_table.values),
            x_if=torch.from_numpy(item_feat_table.values),
            user_features_supplied=user_features_supplied,
            item_features_supplied=item_features_supplied,
        ).to(self.device)

        self.dataset = dataset
        self.model = model
        self.optimizer = build_optimizer(model, self.config)
        self.user_features_supplied = user_features_supplied
        self.item_features_supplied = item_features_supplied
        self._user_feature_columns = user_feat_table.num_features
        self._item_feature_columns = item_feat_table.num_features

    def _report_dropped_ids(self, mapped: MappedInteractions) -> None:
        """Print a console message naming interaction ids that couldn't be mapped.

        `fit_partial` cannot introduce user/item ids that weren't present at the
        first `fit()`; such rows are dropped. Rather than dropping them silently
        (the original library's quirk), surface exactly which ids were dropped.
        """
        if mapped.dropped_rows == 0:
            return
        parts = []
        if len(mapped.dropped_user_ids) > 0:
            parts.append(f"user_id {mapped.dropped_user_ids.tolist()}")
        if len(mapped.dropped_item_ids) > 0:
            parts.append(f"item_id {mapped.dropped_item_ids.tolist()}")
        print(
            f"fit_partial: dropped {mapped.dropped_rows} interaction row(s) -- "
            f"{' / '.join(parts)} not in original fit"
        )

    def _apply_partial_feature_update(self, features: Any, entity_name: str) -> None:
        """Merge a partial feature table into the existing `x_uf`/`x_if` buffer.

        Omitting `features` (``None``) leaves the buffer untouched -- features
        persist from the last time they were supplied. A supplied table may cover
        just a subset of known ids (down to one row); those rows are overwritten
        and every other row is left as-is. See `features.update_feature_rows`.
        """
        if features is None:
            return  # keep the existing buffer -- features are not re-required each call
        assert self.model is not None and self.dataset is not None
        supplied_flag = (
            self.user_features_supplied if entity_name == "user" else self.item_features_supplied
        )
        if not supplied_flag:
            raise ValueError(
                f"[{entity_name}_features] can't be introduced on a fit_partial() call -- the "
                f"model was first fit without {entity_name} features, and the feature-factor "
                f"weight matrix's shape is fixed at the first fit()."
            )
        index = self.dataset.user_index if entity_name == "user" else self.dataset.item_index
        buffer = self.model.x_uf if entity_name == "user" else self.model.x_if
        existing = buffer.detach().cpu().numpy()
        update = update_feature_rows(existing, features, index, entity_name)
        if len(update.dropped_ids) > 0:
            n_dropped = len(update.dropped_ids)
            print(
                f"fit_partial: [{entity_name}_features] skipped {n_dropped} row(s) -- "
                f"{entity_name}_id {update.dropped_ids.tolist()} not in original fit"
            )
        new_buffer = torch.from_numpy(update.values).to(self.device)
        if entity_name == "user":
            self.model.x_uf = new_buffer
        else:
            self.model.x_if = new_buffer

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def fit(
        self,
        interactions: Any,
        user_features: Any | None = None,
        item_features: Any | None = None,
        sample_weight: Any | None = None,
        epochs: int = 1,
        verbose: bool = False,
    ) -> RankFM:
        """Clear previous model state and learn new model weights using the input data."""
        self._reset_state()
        self.fit_partial(interactions, user_features, item_features, sample_weight, epochs, verbose)
        return self

    def fit_partial(
        self,
        interactions: Any,
        user_features: Any | None = None,
        item_features: Any | None = None,
        sample_weight: Any | None = None,
        epochs: int = 1,
        verbose: bool = False,
    ) -> RankFM:
        """Learn/update model weights using the input data, resuming from current state."""
        if not (isinstance(epochs, int) and epochs >= 1):
            raise ValueError("[epochs] must be a positive integer")
        if not isinstance(verbose, bool):
            raise ValueError("[verbose] must be a boolean value")

        source = self._as_source(interactions, sample_weight)

        # An on-disk ChunkedFileSource routes to out-of-core streaming training;
        # in-memory DataFrame/ndarray inputs keep the exact resident path.
        if isinstance(source, ChunkedFileSource):
            return self._fit_partial_streaming(
                source, user_features, item_features, epochs, verbose
            )

        if not self.is_fit:
            dataset = Dataset.build(source)
            self._init_first_fit(dataset, user_features, item_features)
        else:
            assert self.dataset is not None and self.model is not None
            # Map the new interactions through the fixed (first-fit) id index,
            # replacing the training rows and unioning the observed set. Ids that
            # weren't present at the first fit() can't be added -- they're dropped
            # and reported. Works uniformly whether the model is in-memory or was
            # reloaded from a slim checkpoint (empty history that accumulates here).
            dataset, mapped = self.dataset.with_new_batch(source)
            self._report_dropped_ids(mapped)

            # Feature buffers persist across calls: omit to keep them, or supply a
            # partial table (a subset of ids, same columns) to update just those
            # entities' feature rows -- the v_uf/v_if weight-matrix shape stays
            # fixed from the first fit().
            self._apply_partial_feature_update(user_features, "user")
            self._apply_partial_feature_update(item_features, "item")
            self.dataset = dataset

        assert self.dataset is not None and self.model is not None
        trainer = Trainer(self.model, self.dataset, self.config, optimizer=self.optimizer)
        trainer.run(epochs=epochs, verbose=verbose)
        self.is_fit = True
        return self

    def _fit_partial_streaming(
        self,
        source: ChunkedFileSource,
        user_features: Any,
        item_features: Any,
        epochs: int,
        verbose: bool,
    ) -> RankFM:
        """Out-of-core `fit`/`fit_partial` over an on-disk source.

        First fit: one streaming pass builds the id indices (rows never
        materialized); the model gets an index-only Dataset. Later fit_partial:
        the fixed indices are reused and feature buffers can be partially updated
        just like the in-memory path. Training runs via `StreamingTrainer` with
        per-batch negative-sample exclusion. Unknown ids in the stream are
        dropped per chunk (a full drop-report would require an extra pass).
        """
        if not self.is_fit:
            user_index, item_index = Dataset.build_indices(source)
            self._init_first_fit(
                Dataset.index_only(user_index, item_index), user_features, item_features
            )
        else:
            assert self.dataset is not None and self.model is not None
            self._apply_partial_feature_update(user_features, "user")
            self._apply_partial_feature_update(item_features, "item")

        assert self.dataset is not None and self.model is not None
        trainer = StreamingTrainer(
            self.model,
            source,
            self.dataset.user_index,
            self.dataset.item_index,
            self.config,
            optimizer=self.optimizer,
        )
        trainer.run(epochs=epochs, verbose=verbose)
        self.is_fit = True
        return self

    def save(self, path: str | Path) -> None:
        """Persist the fitted model to `path` via `torch.save`.

        Deliberately a **slim** checkpoint: it saves the model architecture,
        learned weights (`model.state_dict()`, which already includes the dense
        feature buffers `x_uf`/`x_if`), the two id indices, the feature
        schema recorded by the first `fit()`, and the optimizer's state --
        everything needed to `score`/`recommend`/`similar_*` or resume
        training with `fit_partial` exactly where it left off. The optimizer
        state is what makes a resumed Adagrad/Adam run continue with its
        accumulated per-parameter history instead of restarting it; it is
        about the size of the weights for Adagrad, twice that for Adam, and
        empty for SGD.
        It does **not** persist the per-interaction training rows or the
        observed-items exclusion set (potentially tens of millions of rows);
        those aren't needed for inference, and after reload the negative-sampling
        history starts empty and re-accumulates from any post-reload
        `fit_partial` calls. Inference never reads that history: `recommend`
        leaves out whatever items the caller passes with each user.

        Weights are saved via `state_dict()` rather than pickling the
        `nn.Module` directly, and the checkpoint carries an explicit version
        tag, so a future format change (or a mismatched library version) fails
        `load()` with a clear error instead of a cryptic unpickling error.
        """
        if not self.is_fit:
            raise RuntimeError("you must fit the model prior to saving it")
        assert self.dataset is not None and self.model is not None
        assert self.optimizer is not None

        checkpoint = {
            "checkpoint_version": _CHECKPOINT_VERSION,
            "config": self.config,
            "user_index": self.dataset.user_index,
            "item_index": self.dataset.item_index,
            "model_arch": {
                "num_users": len(self.dataset.user_index),
                "num_items": len(self.dataset.item_index),
                "factors": self.config.factors,
                "sigma": self.config.sigma,
                "alpha": self.config.alpha,
                "beta": self.config.beta,
                "num_user_features": int(self.model.x_uf.shape[1]),
                "num_item_features": int(self.model.x_if.shape[1]),
            },
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "user_features_supplied": self.user_features_supplied,
            "item_features_supplied": self.item_features_supplied,
            "user_feature_columns": self._user_feature_columns,
            "item_feature_columns": self._item_feature_columns,
        }
        torch.save(checkpoint, path)

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device | None = None) -> RankFM:
        """Reload a model saved with `save`.

        :param device: place the reloaded model on this device instead of the
            one recorded in the saved config -- e.g. load a GPU-trained
            checkpoint onto a CPU-only machine with ``device="cpu"``.
        :raises ValueError: if the checkpoint's version tag isn't one this
            version of the library knows how to read.

        Security note: like `pickle.load`/`torch.load` in general, this
        executes arbitrary Python objects embedded in the file (the id index
        and config are plain pickled objects, not just tensors) -- only load
        checkpoints you trust.
        """
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        version = checkpoint.get("checkpoint_version")
        if version != _CHECKPOINT_VERSION:
            raise ValueError(
                f"unsupported checkpoint version {version!r} (this version of "
                f"rankfm_torch reads version {_CHECKPOINT_VERSION}) -- the file was "
                f"likely saved by an incompatible library version"
            )

        config = checkpoint["config"]
        if "optimizer" not in vars(config):
            # saved before the `optimizer` option existed, when training was
            # always plain SGD: record that, rather than let the unpickled
            # config fall through to today's default optimizer
            config = replace(config, optimizer="sgd")
        if device is not None:
            config = replace(config, device=str(device))
        instance = cls(config=config)

        arch = checkpoint["model_arch"]
        x_uf = torch.zeros(arch["num_users"], arch["num_user_features"])
        x_if = torch.zeros(arch["num_items"], arch["num_item_features"])
        model = RankFMModule(
            num_users=arch["num_users"],
            num_items=arch["num_items"],
            factors=arch["factors"],
            sigma=arch["sigma"],
            alpha=arch["alpha"],
            beta=arch["beta"],
            x_uf=x_uf,
            x_if=x_if,
            user_features_supplied=checkpoint["user_features_supplied"],
            item_features_supplied=checkpoint["item_features_supplied"],
        )
        model.load_state_dict(checkpoint["model_state"])
        model = model.to(instance.device)

        instance.dataset = Dataset.index_only(
            checkpoint["user_index"], checkpoint["item_index"]
        )
        instance.model = model
        instance.optimizer = build_optimizer(model, config)
        # absent from checkpoints written before optimizer state was saved;
        # those resume with a fresh optimizer, as every fit_partial then did
        optimizer_state = checkpoint.get("optimizer_state")
        if optimizer_state is not None:
            instance.optimizer.load_state_dict(optimizer_state)
        instance.user_features_supplied = checkpoint["user_features_supplied"]
        instance.item_features_supplied = checkpoint["item_features_supplied"]
        instance._user_feature_columns = checkpoint["user_feature_columns"]
        instance._item_feature_columns = checkpoint["item_feature_columns"]
        instance.is_fit = True
        return instance

    # ------------------------------------------------------------------
    # inference: score() ranks a given list, recommend() returns the top k
    # ------------------------------------------------------------------

    def _inference(self, user_features: Any | None, item_features: Any | None) -> _Inference:
        """Resolve the per-call feature tables into what `score`/`recommend` need."""
        assert self.dataset is not None and self.model is not None
        model = self.model

        uf_ids: pd.Index | None = None
        uf_values: np.ndarray | None = None
        if user_features is not None:
            if not self.user_features_supplied:
                raise ValueError(
                    "[user_features] can't be used: the model was fit without user features"
                )
            uf_ids, uf_values = ad_hoc_feature_table(user_features, model.v_uf.shape[0], "user")

        item_index = self.dataset.item_index
        x_if: torch.Tensor | None = None
        num_new = 0
        if item_features is not None:
            if not self.item_features_supplied:
                raise ValueError(
                    "[item_features] can't be used: the model was fit without item features"
                )
            if_ids, if_values = ad_hoc_feature_table(item_features, model.v_if.shape[0], "item")
            positions = item_index.to_index(if_ids.to_numpy())
            known = ~np.isnan(positions)
            x_if = model.x_if.clone()
            if known.any():
                rows = torch.from_numpy(positions[known].astype(np.int64)).to(self.device)
                x_if[rows] = torch.from_numpy(if_values[known]).to(self.device)
            num_new = int((~known).sum())
            if num_new:
                new_rows = torch.from_numpy(if_values[~known]).to(self.device)
                x_if = torch.cat([x_if, new_rows])
                new_ids = if_ids.to_numpy()[~known]
                item_index = IdIndex(ids=np.concatenate([item_index.ids, new_ids]))

        with torch.no_grad():
            bias, latent, factor = model.item_terms(x_if, num_new)
        return _Inference(item_index, bias, latent, factor, uf_ids, uf_values)

    def _user_terms(
        self, ctx: _Inference, users_arr: np.ndarray
    ) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
        """Which of `users_arr` can be scored, and the user-side terms for those.

        A user can be scored if the model trained on it, or if `user_features`
        has a row for it. A row for a known user replaces its stored features
        for this call.

        :return: ``(scorable, user_full, user_latent)``; the tensors have one
            row per scorable user, in `users_arr` order.
        """
        assert self.dataset is not None and self.model is not None
        u_idx = self.dataset.user_index.to_index(users_arr)
        known = ~np.isnan(u_idx)
        if ctx.uf_ids is not None:
            # get_indexer accepts any array-like at runtime; pandas-stubs types it as Index
            feat_pos = ctx.uf_ids.get_indexer(users_arr)  # type: ignore[arg-type]
        else:
            feat_pos = np.full(len(users_arr), -1, dtype=np.int64)
        has_features = feat_pos >= 0
        scorable = known | has_features

        idx = np.where(known, u_idx, 0.0)[scorable].astype(np.int64)
        idx_t = torch.from_numpy(idx).to(self.device)
        known_t = torch.from_numpy(known[scorable]).to(self.device)
        with torch.no_grad():
            x_uf = self.model.x_uf[idx_t]
            if has_features.any():
                assert ctx.uf_values is not None
                given = has_features[scorable]
                x_uf = x_uf.clone()
                x_uf[torch.from_numpy(given).to(self.device)] = torch.from_numpy(
                    ctx.uf_values[feat_pos[scorable][given]]
                ).to(self.device)
            user_full, user_latent = self.model.user_terms(idx_t, known_t, x_uf)
        return scorable, user_full, user_latent

    def _check_inference_call(self, cold_start: str) -> None:
        if not self.is_fit:
            raise RuntimeError("you must fit the model prior to scoring or recommending")
        if cold_start not in ("nan", "drop"):
            raise ValueError("param [cold_start] must be set to either 'nan' or 'drop'")

    def score(
        self,
        data: Any,
        cold_start: ColdStart = "nan",
        user_features: Any | None = None,
        item_features: Any | None = None,
        user_batch_size: int | None = None,
        output_path: str | Path | None = None,
        output_format: FileFormat = "parquet",
    ) -> pd.DataFrame | Path:
        """Rank a given list of items for each user.

        :param data: a table whose first column is the user id and whose second
            column holds a list of item ids to rank for that user (see
            `rankfm_torch.items_by_user` to build one from interaction rows).
            A row with an empty or missing list produces no output.
        :param cold_start: what to do with a (user, item) that can't be scored
            because the user or the item is unknown to the model and has no
            row in `user_features` / `item_features`: ``"nan"`` keeps the row
            with a ``NaN`` score and rank, after that user's ranked items;
            ``"drop"`` removes it.
        :param user_features: optional feature table in `fit`'s format (first
            column the user id, the rest numeric). It need not be complete. A
            row for a known user replaces that user's stored features for this
            call only; a row for an unknown user lets that user be scored from
            features alone. The model is not modified.
        :param item_features: the same for items. An unknown item with a row
            here is scored from its features alone.
        :param user_batch_size: if set, process this many input rows at a time.
        :param output_path: if set, write the result to this directory as one
            file per batch and return the directory `Path`.
        :param output_format: ``"parquet"`` or ``"csv"`` for `output_path`.
        :return: long table with columns ``user_id``, ``item_id``, ``score``,
            ``rank`` (1 = best within the user's list), in input row order and
            then by rank.
        :raises ValueError: if `data` has no list column, or a feature table
            doesn't match the columns the model was fit with.
        """
        self._check_inference_call(cold_start)
        users_arr, lists = split_user_table(data)
        if lists is None:
            raise ValueError(
                "[data] needs a second column holding the list of items to rank for each user"
            )
        ctx = self._inference(user_features, item_features)

        out_dir = Path(output_path) if output_path is not None else None
        batch = user_batch_size or (_DEFAULT_SCORE_USER_BATCH if out_dir else len(users_arr))
        frames: list[pd.DataFrame] = []
        for shard, start in enumerate(range(0, len(users_arr), max(batch, 1))):
            frame = self._score_chunk(
                ctx, users_arr[start : start + batch], lists.iloc[start : start + batch], cold_start
            )
            if out_dir is not None:
                _write_shard(frame, out_dir, f"scores_{shard}", output_format)
            else:
                frames.append(frame)

        if out_dir is not None:
            return out_dir
        if not frames:
            return self._score_chunk(ctx, users_arr, lists, cold_start)
        return pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]

    def _score_chunk(
        self, ctx: _Inference, users_arr: np.ndarray, lists: pd.Series, cold_start: ColdStart
    ) -> pd.DataFrame:
        """`score` for one batch of input rows."""
        assert self.model is not None
        rows, items = explode_lists(lists)
        scorable, user_full, user_latent = self._user_terms(ctx, users_arr)
        item_idx = ctx.item_index.to_index(items)
        valid = scorable[rows] & ~np.isnan(item_idx)

        scores = np.full(len(rows), np.nan, dtype=np.float32)
        if valid.any():
            row_of = np.cumsum(scorable) - 1  # input row -> row of the user-term tensors
            u_t = torch.from_numpy(row_of[rows[valid]]).to(self.device)
            i_t = torch.from_numpy(item_idx[valid].astype(np.int64)).to(self.device)
            with torch.no_grad():
                picked = self.model.pair_scores(
                    user_full[u_t],
                    user_latent[u_t],
                    ctx.bias[i_t],
                    ctx.latent[i_t],
                    ctx.factor[i_t],
                )
            scores[valid] = picked.cpu().numpy().astype(np.float32)

        # by input row, then best score first; unscored pairs go last. lexsort is
        # stable, so ties keep the order the caller listed them in.
        order = np.lexsort((np.where(valid, -scores, np.inf), rows))
        rows, items, scores, valid = rows[order], items[order], scores[order], valid[order]
        position = np.arange(len(rows))
        starts = np.r_[True, rows[1:] != rows[:-1]] if len(rows) else np.empty(0, dtype=bool)
        rank = position - np.maximum.accumulate(np.where(starts, position, 0)) + 1

        frame = pd.DataFrame(
            {
                "user_id": users_arr[rows],
                "item_id": items,
                "score": scores,
                "rank": pd.array(rank, dtype="Int64"),
            }
        )
        frame.loc[~valid, "rank"] = pd.NA
        if cold_start == "drop":
            frame = frame[valid].reset_index(drop=True)
        return frame

    def _top_items(
        self,
        scores: torch.Tensor,
        rows: np.ndarray,
        cols: np.ndarray,
        n_items: int,
        item_index: IdIndex,
    ) -> np.ndarray:
        """Raw ids of each row's `n_items` best-scoring items, skipping masked ones.

        `scores` is a ``(B, items)`` matrix on the model's device and is
        modified in place: every ``(rows[k], cols[k])`` entry is set to ``-inf``
        so it can't be selected, then one `torch.topk` picks the top items for
        the whole batch. Where fewer than `n_items` unmasked items exist, the
        tail of that row is ``NaN``.
        """
        if len(rows):
            scores[
                torch.from_numpy(rows).to(scores.device),
                torch.from_numpy(cols).to(scores.device),
            ] = float("-inf")
        k = min(n_items, scores.shape[1])
        values, indices = torch.topk(scores, k, dim=1)
        picked = indices.cpu().numpy().astype(np.float64)
        picked[np.isneginf(values.cpu().numpy())] = np.nan

        out = np.full((scores.shape[0], n_items), np.nan, dtype=object)
        out[:, :k] = item_index.to_id(picked)
        return out

    def recommend(
        self,
        users: Any,
        n_items: int = 10,
        cold_start: ColdStart = "nan",
        user_features: Any | None = None,
        item_features: Any | None = None,
        user_batch_size: int | None = None,
        output_path: str | Path | None = None,
        output_format: FileFormat = "parquet",
    ) -> pd.DataFrame | Path:
        """Top `n_items` items for each user, optionally leaving some items out.

        The model keeps no purchase history for this. To leave out what a user
        already bought, pass those items with the user: the same call works for
        a model fit in memory, fit from files, or reloaded from a checkpoint.

        :param users: the users to recommend for. Either user ids alone (list,
            Series, 1-D array, one-column table), or a table whose first column
            is the user id and whose second column holds a list of item ids to
            leave out of that user's top k (see `rankfm_torch.items_by_user`).
            ``None``, ``NaN`` or an empty list means nothing is left out for
            that user; ids the model doesn't know are ignored.
        :param cold_start: a user who can't be scored (unknown, with no row in
            `user_features`), or who has fewer than `n_items` items left, gets
            ``NaN`` padding with ``"nan"`` and is removed with ``"drop"``.
        :param user_features: optional feature table in `fit`'s format (first
            column the user id, the rest numeric). It need not be complete. A
            row for a known user replaces that user's stored features for this
            call only; a row for an unknown user lets that user be scored from
            features alone. The model is not modified.
        :param item_features: the same for items. An unknown item with a row
            here is scored from its features alone and joins the candidates.
        :param user_batch_size: if set, score this many users at a time (only
            ``user_batch_size x items`` scores are held at once).
        :param output_path: if set, write the recommendations to this directory
            as one file per batch (``user_id``, ``rec_0`` ...) and return the
            directory `Path`.
        :param output_format: ``"parquet"`` or ``"csv"`` for `output_path`.
        :return: DataFrame indexed by user id, one column per rank.
        :raises ValueError: if a feature table doesn't match the columns the
            model was fit with.
        """
        self._check_inference_call(cold_start)
        users_arr, lists = split_user_table(users)
        ctx = self._inference(user_features, item_features)

        out_dir = Path(output_path) if output_path is not None else None
        batch = user_batch_size or (_DEFAULT_RECOMMEND_USER_BATCH if out_dir else len(users_arr))
        frames: list[pd.DataFrame] = []
        for shard, start in enumerate(range(0, len(users_arr), max(batch, 1))):
            chunk_lists = None if lists is None else lists.iloc[start : start + batch]
            recs = self._recommend_chunk(
                ctx, users_arr[start : start + batch], chunk_lists, n_items, cold_start
            )
            if out_dir is not None:
                self._write_recs_shard(recs, out_dir, shard, output_format)
            else:
                frames.append(recs)

        if out_dir is not None:
            return out_dir
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames) if len(frames) > 1 else frames[0]

    def _recommend_chunk(
        self,
        ctx: _Inference,
        users_arr: np.ndarray,
        lists: pd.Series | None,
        n_items: int,
        cold_start: ColdStart,
    ) -> pd.DataFrame:
        """Top-N recommendations for one batch of users (the core of `recommend`)."""
        assert self.model is not None
        scorable, user_full, user_latent = self._user_terms(ctx, users_arr)
        result = np.full((len(users_arr), n_items), np.nan, dtype=object)

        if scorable.any():
            with torch.no_grad():
                scores = self.model.matrix_scores(
                    user_full, user_latent, ctx.bias, ctx.latent, ctx.factor
                )
            mask_rows = mask_cols = np.empty(0, dtype=np.int64)
            if lists is not None:
                rows, items = explode_lists(lists)
                item_idx = ctx.item_index.to_index(items)
                keep = scorable[rows] & ~np.isnan(item_idx)
                row_of = np.cumsum(scorable) - 1  # input row -> row of the score matrix
                mask_rows = row_of[rows[keep]]
                mask_cols = item_idx[keep].astype(np.int64)
            result[scorable] = self._top_items(
                scores, mask_rows, mask_cols, n_items, ctx.item_index
            )

        recs = pd.DataFrame(result, index=users_arr)
        return recs if cold_start == "nan" else recs.dropna(how="any")

    @staticmethod
    def _write_recs_shard(
        recs: pd.DataFrame, out_dir: Path, shard_num: int, output_format: FileFormat
    ) -> None:
        """Write one chunk's recommendations as a shard: user_id column + rec_0..rec_{n-1}."""
        df = recs.copy()
        df.columns = pd.Index([f"rec_{k}" for k in range(df.shape[1])])
        df = df.reset_index(names="user_id")
        _write_shard(df, out_dir, f"recs_{shard_num}", output_format)

    def similar_items(self, item_id: Any, n_items: int = 10) -> np.ndarray:
        """Most similar items to `item_id`, wrt latent factor space representation."""
        if not self.is_fit:
            raise RuntimeError("you must fit the model prior to generating similarities")
        assert self.dataset is not None and self.model is not None

        item_idx = self.dataset.item_index.get_index(item_id)
        if item_idx is None:
            raise AssertionError("you must select an [item_id] present in the training data")

        with torch.no_grad():
            latent = self.model.latent_item_representation()
            similarities = (latent @ latent[item_idx]).cpu().numpy()

        order = np.argsort(similarities)[::-1]
        order = order[order != item_idx][:n_items]
        return self.dataset.item_index.to_id(order.astype(np.int64))

    @property
    def user_id(self) -> pd.Series:
        """Sorted unique user identifiers seen during training."""
        assert self.dataset is not None
        return pd.Series(self.dataset.user_index.ids)

    @property
    def item_id(self) -> pd.Series:
        """Sorted unique item identifiers seen during training."""
        assert self.dataset is not None
        return pd.Series(self.dataset.item_index.ids)

    def similar_users(self, user_id: Any, n_users: int = 10) -> np.ndarray:
        """Most similar users to `user_id`, wrt latent factor space representation."""
        if not self.is_fit:
            raise RuntimeError("you must fit the model prior to generating similarities")
        assert self.dataset is not None and self.model is not None

        user_idx = self.dataset.user_index.get_index(user_id)
        if user_idx is None:
            raise AssertionError("you must select an [user_id] present in the training data")

        with torch.no_grad():
            latent = self.model.latent_user_representation()
            similarities = (latent @ latent[user_idx]).cpu().numpy()

        order = np.argsort(similarities)[::-1]
        order = order[order != user_idx][:n_users]
        return self.dataset.user_index.to_id(order.astype(np.int64))
