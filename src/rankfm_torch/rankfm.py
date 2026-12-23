"""High-level `RankFM` estimator: mirrors the original rankfm.RankFM public API."""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch

from rankfm_torch.config import RankFMConfig
from rankfm_torch.data.in_memory import InMemorySource, get_data
from rankfm_torch.data.protocol import InteractionsSource
from rankfm_torch.data.streaming import ChunkedFileSource, FileFormat
from rankfm_torch.dataset import Dataset, MappedInteractions
from rankfm_torch.features import FeatureTable, parse_ad_hoc_features, update_feature_rows
from rankfm_torch.model import RankFMModule
from rankfm_torch.splitting import _write_shard
from rankfm_torch.streaming_training import StreamingTrainer
from rankfm_torch.training import Trainer

ColdStart = Literal["nan", "drop"]

# default chunk sizes when recommend()/predict() are asked to stream (output_path
# set, or the batch-size arg left unspecified but streaming was requested)
_DEFAULT_RECOMMEND_USER_BATCH = 10_000
_DEFAULT_PREDICT_PAIR_BATCH = 100_000

# Bump when the checkpoint dict's structure changes, so `load` can fail with a
# clear error on an old/incompatible file instead of a cryptic KeyError or
# shape mismatch.
#   v2: slim checkpoint -- interaction rows + observed set no longer persisted;
#       user_index/item_index saved directly instead of the full Dataset.
_CHECKPOINT_VERSION = 2


class RankFM:
    """Factorization Machines for ranking problems with implicit feedback data.

    A PyTorch-batched reimplementation of the original ``rankfm.RankFM``,
    preserving its public API (`fit`, `fit_partial`, `predict`, `recommend`,
    `similar_items`, `similar_users`) and its notable quirk: `fit_partial` on
    an already-fit model does not accept new user/item ids -- the ID index is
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
        trainer = Trainer(self.model, self.dataset, self.config)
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
            self.model, source, self.dataset.user_index, self.dataset.item_index, self.config
        )
        trainer.run(epochs=epochs, verbose=verbose)
        self.is_fit = True
        return self

    def save(self, path: str | Path) -> None:
        """Persist the fitted model to `path` via `torch.save`.

        Deliberately a **slim** checkpoint: it saves the model architecture,
        learned weights (`model.state_dict()`, which already includes the dense
        feature buffers `x_uf`/`x_if`), the two id indices, and the feature
        schema recorded by the first `fit()` -- everything needed to
        `predict`/`recommend`/`similar_*` or resume training with `fit_partial`.
        It does **not** persist the per-interaction training rows or the
        observed-items exclusion set (potentially tens of millions of rows);
        those aren't needed for inference, and after reload the negative-sampling
        history starts empty and re-accumulates from any post-reload
        `fit_partial` calls. To exclude a user's prior items from
        `recommend` after reload, pass them via `exclude_items`.

        Weights are saved via `state_dict()` rather than pickling the
        `nn.Module` directly, and the checkpoint carries an explicit version
        tag, so a future format change (or a mismatched library version) fails
        `load()` with a clear error instead of a cryptic unpickling error.
        """
        if not self.is_fit:
            raise RuntimeError("you must fit the model prior to saving it")
        assert self.dataset is not None and self.model is not None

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
        instance.user_features_supplied = checkpoint["user_features_supplied"]
        instance.item_features_supplied = checkpoint["item_features_supplied"]
        instance._user_feature_columns = checkpoint["user_feature_columns"]
        instance._item_feature_columns = checkpoint["item_feature_columns"]
        instance.is_fit = True
        return instance

    def predict(
        self,
        pairs: Any,
        cold_start: ColdStart = "nan",
        new_user_features: Any | None = None,
        pair_batch_size: int | None = None,
        output_path: str | Path | None = None,
        output_format: FileFormat = "parquet",
    ) -> np.ndarray | Path:
        """Predicted pointwise utility scores for all (user, item) pairs.

        For pair sets too large to score at once, set `pair_batch_size` to score
        in chunks (bounded memory), and/or `output_path` to write scores to
        sharded parquet/csv (columns ``user_id``, ``item_id``, ``score``) and
        return the directory `Path` instead of an array.

        :param pair_batch_size: if set, score `pairs` in row-chunks of this size.
        :param output_path: if set, stream scores to this directory as sharded
            files (one per chunk) and return the directory `Path`.
        :param output_format: ``"parquet"`` or ``"csv"`` for `output_path`.
        :param new_user_features: optional ad-hoc feature table (same format
            as `fit`'s `user_features`: first column is the raw user id,
            remaining columns are numeric features) for users **not** present
            in the training data. Any requested user id found here is scored
            using `RankFMModule.score_cold_users` (no learned `v_u`, since one
            doesn't exist) instead of being treated as cold-start/missing.
            Ids already known from training always use their learned `v_u`
            regardless of also appearing here. See ``docs/method.md``'s
            "Scoring a brand-new user" section.
        :raises ValueError: if `new_user_features`'s feature-column count
            doesn't match the number of user-feature columns the model was
            fit with.
        """
        if not self.is_fit:
            raise RuntimeError("you must fit the model prior to generating predictions")
        assert self.dataset is not None and self.model is not None
        if cold_start not in ("nan", "drop"):
            raise ValueError("param [cold_start] must be set to either 'nan' or 'drop'")

        data = get_data(pairs)
        if data.ndim != 2 or data.shape[1] != 2:
            raise AssertionError("[pairs] should be: [user_id, item_id]")

        if pair_batch_size is None and output_path is None:
            scores = self._predict_array(data, new_user_features)
            return scores if cold_start == "nan" else scores[~np.isnan(scores)]

        return self._predict_streaming(
            data, cold_start, new_user_features, pair_batch_size, output_path, output_format
        )

    def _predict_array(self, data: np.ndarray, new_user_features: Any | None) -> np.ndarray:
        """Raw pointwise scores for a `(N, 2)` [user_id, item_id] block (unknown -> NaN)."""
        assert self.dataset is not None and self.model is not None

        u_idx = self.dataset.user_index.to_index(data[:, 0])
        i_idx = self.dataset.item_index.to_index(data[:, 1])
        known_user = ~np.isnan(u_idx)
        known_item = ~np.isnan(i_idx)

        scores = np.full(len(u_idx), np.nan, dtype=np.float32)

        valid = known_user & known_item
        if valid.any():
            u_t = torch.from_numpy(u_idx[valid].astype(np.int64)).to(self.device)
            i_t = torch.from_numpy(i_idx[valid].astype(np.int64)).to(self.device)
            with torch.no_grad():
                batch_scores = self.model.score_batch(u_t, i_t)
            scores[valid] = batch_scores.cpu().numpy().astype(np.float32)

        if new_user_features is not None:
            cold_features = parse_ad_hoc_features(
                new_user_features, self.model.v_uf.shape[0], "user"
            )
            cold_candidates = (~known_user) & known_item
            positions = [
                pos
                for pos in np.nonzero(cold_candidates)[0]
                if data[pos, 0] in cold_features
            ]
            if positions:
                x_uf_new = torch.tensor(
                    np.stack([cold_features[data[pos, 0]] for pos in positions]),
                    dtype=torch.float32,
                    device=self.device,
                )
                i_t = torch.from_numpy(i_idx[positions].astype(np.int64)).to(self.device)
                with torch.no_grad():
                    cold_scores = self.model.score_cold_users(i_t, x_uf_new)
                scores[positions] = cold_scores.cpu().numpy().astype(np.float32)

        return scores

    def _predict_streaming(
        self,
        data: np.ndarray,
        cold_start: ColdStart,
        new_user_features: Any | None,
        pair_batch_size: int | None,
        output_path: str | Path | None,
        output_format: FileFormat,
    ) -> np.ndarray | Path:
        """Chunked `predict`: score `data` in row-blocks, returning or writing shards."""
        batch = pair_batch_size or _DEFAULT_PREDICT_PAIR_BATCH
        out_dir = Path(output_path) if output_path is not None else None

        parts: list[np.ndarray] = []
        shard = 0
        for start in range(0, len(data), batch):
            block = data[start : start + batch]
            scores = self._predict_array(block, new_user_features)
            keep = ~np.isnan(scores) if cold_start == "drop" else np.ones(len(scores), dtype=bool)
            if out_dir is not None:
                df = pd.DataFrame(
                    {"user_id": block[keep, 0], "item_id": block[keep, 1], "score": scores[keep]}
                )
                _write_shard(df, out_dir, f"scores_{shard}", output_format)
                shard += 1
            else:
                parts.append(scores[keep] if cold_start == "drop" else scores)

        if out_dir is not None:
            return out_dir
        return np.concatenate(parts) if parts else np.array([], dtype=np.float32)

    def _build_exclude_sets(self, users_arr: np.ndarray, exclude_items: Any) -> list[set[int]]:
        """Map a per-user exclude list (aligned to `users`) to internal item-index sets.

        `exclude_items[i]` is an iterable of raw item ids to drop for
        `users_arr[i]`; ``None``, ``NaN``, or an empty iterable all mean "no
        exclusions for this user". Unknown item ids are simply ignored (they
        can't appear in recommendations anyway).
        """
        assert self.dataset is not None
        exclude_list = list(exclude_items)
        if len(exclude_list) != len(users_arr):
            raise ValueError(
                f"[exclude_items] has length {len(exclude_list)} but [users] has length "
                f"{len(users_arr)} -- they must be aligned one-to-one"
            )
        sets: list[set[int]] = []
        for entry in exclude_list:
            if entry is None or (isinstance(entry, float) and np.isnan(entry)):
                sets.append(set())
                continue
            items = list(entry) if not np.isscalar(entry) else [entry]
            if len(items) == 0:
                sets.append(set())
                continue
            idx = self.dataset.item_index.to_index(np.asarray(items, dtype=object))
            sets.append(set(idx[~np.isnan(idx)].astype(np.int64).tolist()))
        return sets

    def recommend(
        self,
        users: Any,
        n_items: int = 10,
        filter_previous: bool = False,
        cold_start: ColdStart = "nan",
        new_user_features: Any | None = None,
        exclude_items: Any | None = None,
        user_batch_size: int | None = None,
        output_path: str | Path | None = None,
        output_format: FileFormat = "parquet",
    ) -> pd.DataFrame | Path:
        """Top-N recommended items for each user.

        By default this scores every requested user at once and returns a
        DataFrame (users as index). For user sets too large to score in one
        shot, set `user_batch_size` to process users in chunks (bounded memory:
        only `user_batch_size x num_items` scores are materialized at a time),
        and/or `output_path` to stream the recommendations to sharded parquet/csv
        instead of returning them in memory.

        :param user_batch_size: if set, score users in chunks of this size and
            concatenate (or write) the results. `users` may be any iterable
            (including a generator), so the full user list is never materialized.
        :param output_path: if set, write recommendations to this directory as
            sharded files (one per user chunk) and return the directory `Path`
            instead of a DataFrame; nothing large is held in memory. Combine with
            `user_batch_size` to control shard size (defaults to
            `_DEFAULT_RECOMMEND_USER_BATCH`).
        :param output_format: ``"parquet"`` or ``"csv"`` for `output_path`.
        :param exclude_items: optional per-user list of item ids to exclude from
            that user's recommendations, aligned one-to-one with `users` (so
            `exclude_items[i]` applies to `users[i]`). Each entry is an iterable
            of raw item ids; ``None``, ``NaN`` (a missing DataFrame cell), or an
            empty list all mean "no exclusions for this user". This is the
            supported way to filter a user's prior items after `load()` (a slim
            checkpoint carries no observed history, so `filter_previous` finds
            nothing). Applies to both known and cold-start users.
        :param new_user_features: optional ad-hoc feature table (same format
            as `fit`'s `user_features`: first column is the raw user id,
            remaining columns are numeric features) for users **not** present
            in the training data. Any requested user found here gets
            recommendations from `RankFMModule.all_item_scores_cold` (no
            learned `v_u`) instead of an all-NaN/dropped row. `filter_previous`
            is a no-op for these users since they have no observed history.
            See ``docs/method.md``'s "Scoring a brand-new user" section.
        :raises ValueError: if `new_user_features`'s feature-column count
            doesn't match the number of user-feature columns the model was
            fit with, or if `exclude_items` isn't aligned to `users`.
        """
        if not self.is_fit:
            raise RuntimeError("you must fit the model prior to generating recommendations")
        assert self.dataset is not None and self.model is not None

        if user_batch_size is None and output_path is None:
            return self._recommend_chunk(
                np.asarray(list(users)),
                n_items,
                filter_previous,
                cold_start,
                new_user_features,
                exclude_items,
            )
        return self._recommend_streaming(
            users,
            n_items,
            filter_previous,
            cold_start,
            new_user_features,
            exclude_items,
            user_batch_size,
            output_path,
            output_format,
        )

    def _recommend_chunk(
        self,
        users_arr: np.ndarray,
        n_items: int,
        filter_previous: bool,
        cold_start: ColdStart,
        new_user_features: Any | None,
        exclude_items: Any | None,
    ) -> pd.DataFrame:
        """Top-N recommendations for one batch of users (the core of `recommend`)."""
        assert self.dataset is not None and self.model is not None

        u_idx = self.dataset.user_index.to_index(users_arr)
        known_mask = ~np.isnan(u_idx)

        exclude_sets = (
            self._build_exclude_sets(users_arr, exclude_items)
            if exclude_items is not None
            else None
        )

        result = np.full((len(users_arr), n_items), np.nan, dtype=object)

        if known_mask.any():
            known_u = u_idx[known_mask].astype(np.int64)
            u_t = torch.from_numpy(known_u).to(self.device)
            with torch.no_grad():
                scores = self.model.all_item_scores(u_t)
            scores_np = scores.cpu().numpy()

            user_items = self.dataset.observed.user_items() if filter_previous else None
            known_positions = np.nonzero(known_mask)[0]

            for row, user_pos in enumerate(known_positions):
                ranked = np.argsort(scores_np[row])[::-1]
                exclude: set[int] = set()
                if filter_previous and user_items is not None:
                    prior = user_items.get(int(known_u[row]), np.empty(0, dtype=np.int64))
                    exclude |= set(prior.tolist())
                if exclude_sets is not None:
                    exclude |= exclude_sets[user_pos]
                if exclude:
                    selected = [item for item in ranked.tolist() if item not in exclude][:n_items]
                else:
                    selected = ranked[:n_items].tolist()
                ids = self.dataset.item_index.to_id(np.array(selected, dtype=np.int64))
                result[user_pos, : len(ids)] = ids

        if new_user_features is not None:
            cold_features = parse_ad_hoc_features(
                new_user_features, self.model.v_uf.shape[0], "user"
            )
            cold_positions = [
                pos
                for pos, (raw_id, known) in enumerate(zip(users_arr, known_mask, strict=True))
                if not known and raw_id in cold_features
            ]
            if cold_positions:
                x_uf_new = torch.tensor(
                    np.stack([cold_features[users_arr[pos]] for pos in cold_positions]),
                    dtype=torch.float32,
                    device=self.device,
                )
                with torch.no_grad():
                    cold_scores = self.model.all_item_scores_cold(x_uf_new)
                cold_scores_np = cold_scores.cpu().numpy()

                for row, cold_user_pos in enumerate(cold_positions):
                    ranked = np.argsort(cold_scores_np[row])[::-1]
                    exclude = exclude_sets[cold_user_pos] if exclude_sets is not None else set()
                    if exclude:
                        selected = [i for i in ranked.tolist() if i not in exclude][:n_items]
                    else:
                        selected = ranked[:n_items].tolist()
                    ids = self.dataset.item_index.to_id(np.array(selected, dtype=np.int64))
                    result[cold_user_pos, : len(ids)] = ids

        recs = pd.DataFrame(result, index=users_arr)

        if cold_start == "nan":
            return recs
        if cold_start == "drop":
            return recs.dropna(how="any")
        raise ValueError("param [cold_start] must be set to either 'nan' or 'drop'")

    def _recommend_streaming(
        self,
        users: Any,
        n_items: int,
        filter_previous: bool,
        cold_start: ColdStart,
        new_user_features: Any | None,
        exclude_items: Any | None,
        user_batch_size: int | None,
        output_path: str | Path | None,
        output_format: FileFormat,
    ) -> pd.DataFrame | Path:
        """Chunked `recommend`: process users in batches, returning or writing shards."""
        batch = user_batch_size or _DEFAULT_RECOMMEND_USER_BATCH
        out_dir = Path(output_path) if output_path is not None else None
        users_iter = iter(users)
        excl_iter: Iterator[Any] | None = iter(exclude_items) if exclude_items is not None else None

        frames: list[pd.DataFrame] = []
        shard = 0
        while True:
            chunk_users = list(itertools.islice(users_iter, batch))
            if not chunk_users:
                break
            chunk_excl = (
                list(itertools.islice(excl_iter, len(chunk_users)))
                if excl_iter is not None
                else None
            )
            recs_chunk = self._recommend_chunk(
                np.asarray(chunk_users),
                n_items,
                filter_previous,
                cold_start,
                new_user_features,
                chunk_excl,
            )
            if out_dir is not None:
                self._write_recs_shard(recs_chunk, out_dir, shard, output_format)
                shard += 1
            else:
                frames.append(recs_chunk)

        if excl_iter is not None and next(excl_iter, None) is not None:
            raise ValueError("[exclude_items] is longer than [users] -- they must be aligned")

        if out_dir is not None:
            return out_dir
        return pd.concat(frames) if frames else pd.DataFrame()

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
