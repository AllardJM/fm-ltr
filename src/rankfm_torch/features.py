"""Validation and alignment of user/item feature tables against the training ID index."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from rankfm_torch.indexing import IdIndex


@dataclass
class FeatureTable:
    """Dense float32 feature matrix, row ``i`` aligned to ``IdIndex`` position ``i``."""

    values: np.ndarray

    @property
    def num_features(self) -> int:
        return int(self.values.shape[1])

    @classmethod
    def empty(cls, num_entities: int) -> FeatureTable:
        """A placeholder feature table (all zeros, one column) for when none are supplied.

        Matches the original's ``np.zeros([len(idx), 1])`` fallback so that the
        dense scoring equation naturally contributes zero for unused feature terms.
        """
        return cls(values=np.zeros((num_entities, 1), dtype=np.float32))

    @classmethod
    def from_source(cls, features: Any, id_index: IdIndex, entity_name: str) -> FeatureTable:
        """Build a feature table from a DataFrame/ndarray whose first column is the ID.

        :param features: DataFrame or ndarray; first column is the raw entity id,
            remaining columns are numeric features.
        :param id_index: the (already built, from interactions) IdIndex for this entity.
        :param entity_name: 'user' or 'item', used only in error messages.
        :raises KeyError: if the ids in `features` do not exactly match `id_index`
            (missing entities, extra unknown entities, or duplicates).
        :raises ValueError: if any non-ID column cannot be cast to float32.
        """
        df = pd.DataFrame(features).copy()
        id_col = df.columns[0]
        df = df.set_index(id_col)

        mapped = id_index.to_index(df.index.to_numpy())
        expected = np.arange(len(id_index))
        if np.isnan(mapped).any() or not np.array_equal(np.sort(mapped.astype(np.int64)), expected):
            raise KeyError(
                f"the {entity_name}s in [{entity_name}_features] do not match "
                f"the {entity_name}s in [interactions]"
            )

        values = df.to_numpy(dtype=np.float32)  # raises ValueError on non-numeric columns
        ordered = np.empty_like(values)
        ordered[mapped.astype(np.int64)] = values
        return cls(values=np.ascontiguousarray(ordered, dtype=np.float32))


@dataclass
class FeatureUpdate:
    """Result of merging a partial feature table into an existing buffer."""

    values: np.ndarray
    dropped_ids: np.ndarray  # distinct raw ids not present in the fixed id_index
    updated_rows: int  # number of buffer rows overwritten


def update_feature_rows(
    existing: np.ndarray, source: Any, id_index: IdIndex, entity_name: str
) -> FeatureUpdate:
    """Overwrite a subset of rows of an existing feature buffer from a partial table.

    Unlike :meth:`FeatureTable.from_source` (which requires the table to cover
    *every* id exactly), this accepts a table for a *subset* of known ids -- down
    to a single row -- and writes those rows into a copy of `existing`, leaving
    all other rows untouched. This backs `RankFM.fit_partial`'s ability to update
    just the users/items touched by a new batch of interactions.

    :param existing: the current ``(num_entities, num_features)`` buffer.
    :param source: DataFrame or ndarray; first column is the raw entity id,
        remaining columns are the same numeric features (same count/order) the
        model was first fit with.
    :param id_index: the fixed (first-fit) IdIndex for this entity.
    :param entity_name: 'user' or 'item', used in error/console messages.
    :raises ValueError: if the feature-column count doesn't match `existing`,
        if an id is duplicated, or if a feature column is non-numeric.
    """
    df = pd.DataFrame(source).copy()
    id_col = df.columns[0]
    df = df.set_index(id_col)

    if df.index.duplicated().any():
        raise ValueError(f"duplicate {entity_name} ids in [{entity_name}_features] update")

    values = df.to_numpy(dtype=np.float32)  # raises ValueError on non-numeric columns
    if values.shape[1] != existing.shape[1]:
        raise ValueError(
            f"[{entity_name}_features] has {values.shape[1]} feature column(s), but the model "
            f"was fit with {existing.shape[1]} {entity_name}-feature column(s) -- the column "
            f"count is fixed for the lifetime of the model."
        )

    mapped = id_index.to_index(df.index.to_numpy())
    known = ~np.isnan(mapped)
    dropped_ids = df.index.to_numpy()[~known]

    updated = np.array(existing, dtype=np.float32, copy=True)
    if known.any():
        rows = mapped[known].astype(np.int64)
        updated[rows] = values[known]
    return FeatureUpdate(
        values=np.ascontiguousarray(updated, dtype=np.float32),
        dropped_ids=dropped_ids,
        updated_rows=int(known.sum()),
    )


def parse_ad_hoc_features(
    source: Any, expected_num_features: int, entity_name: str
) -> dict[Any, np.ndarray]:
    """Parse a small ad-hoc feature table (id + numeric feature columns) into a
    ``{raw_id: float32 feature row}`` dict.

    Unlike :meth:`FeatureTable.from_source`, this does **not** require
    covering every id known to the model -- it's for a handful of ids that
    were never part of the training index, supplied at call time so they can
    still be scored (see ``RankFM.predict``/``RankFM.recommend``'s
    ``new_user_features`` parameter, and ``docs/method.md``'s "Scoring a
    brand-new user" section for why this is mathematically well-defined).

    :param source: DataFrame or ndarray; first column is the raw id, remaining
        columns are numeric features -- same convention as `FeatureTable.from_source`.
    :param expected_num_features: the feature-column count the model was
        actually fit with (`RankFMModule.v_uf.shape[0]` / `.v_if.shape[0]`);
        a mismatch means these ad-hoc features can't be combined with the
        model's learned feature-factor weights.
    :param entity_name: 'user' or 'item', used only in error messages.
    :raises ValueError: if any id is duplicated, if a feature column is
        non-numeric, or if the column count doesn't match `expected_num_features`.
    """
    df = pd.DataFrame(source).copy()
    id_col = df.columns[0]
    df = df.set_index(id_col)

    if df.index.duplicated().any():
        raise ValueError(f"duplicate {entity_name} ids in ad-hoc feature table")

    values = df.to_numpy(dtype=np.float32)  # raises ValueError on non-numeric columns
    if values.shape[1] != expected_num_features:
        raise ValueError(
            f"ad-hoc {entity_name} features have {values.shape[1]} columns, but the "
            f"model was fit with {expected_num_features} {entity_name}-feature columns"
        )
    return {raw_id: values[i] for i, raw_id in enumerate(df.index.tolist())}
