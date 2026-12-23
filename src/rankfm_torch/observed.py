"""Compact structure tracking each user's observed items, for negative-sample exclusion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ObservedItems:
    """Sorted "combined key" record of every observed (user_idx, item_idx) pair.

    The original rankfm stores a ``dict[user_idx] -> sorted np.array[item_idx]``.
    This class instead stores a single sorted 1-D array of
    ``user_idx * num_items + item_idx`` combined keys, which is simple and fast
    to test membership against in bulk (via ``np.searchsorted`` /
    ``torch.searchsorted``) without per-user Python dict lookups.
    """

    keys: np.ndarray
    num_items: int

    @classmethod
    def build(cls, user_idx: np.ndarray, item_idx: np.ndarray, num_items: int) -> ObservedItems:
        user_idx = np.asarray(user_idx, dtype=np.int64)
        item_idx = np.asarray(item_idx, dtype=np.int64)
        keys = np.sort(np.unique(user_idx * num_items + item_idx))
        return cls(keys=keys, num_items=num_items)

    def extend(self, user_idx: np.ndarray, item_idx: np.ndarray) -> ObservedItems:
        """Return a new :class:`ObservedItems` including the given additional pairs.

        Mirrors the original's ``fit_partial`` behavior of *extending* (union),
        not replacing, each user's observed item set.
        """
        user_idx = np.asarray(user_idx, dtype=np.int64)
        item_idx = np.asarray(item_idx, dtype=np.int64)
        new_keys = user_idx * self.num_items + item_idx
        merged = np.union1d(self.keys, new_keys)
        return ObservedItems(keys=merged, num_items=self.num_items)

    def is_observed(self, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
        """Vectorized membership test for (user_idx, item_idx) pairs."""
        user_idx = np.asarray(user_idx, dtype=np.int64)
        item_idx = np.asarray(item_idx, dtype=np.int64)
        keys = user_idx * self.num_items + item_idx
        pos = np.searchsorted(self.keys, keys)
        pos = np.clip(pos, 0, len(self.keys) - 1)
        result: np.ndarray = (self.keys[pos] == keys) & (len(self.keys) > 0)
        return result

    def user_items(self) -> dict[int, np.ndarray]:
        """Reconstruct a ``dict[user_idx] -> sorted np.array[item_idx]`` view.

        Only needed for ``filter_previous=True`` in ``recommend()`` — built on
        demand rather than maintained continuously.
        """
        if len(self.keys) == 0:
            return {}
        user_idx = self.keys // self.num_items
        item_idx = self.keys % self.num_items
        order = np.argsort(user_idx, kind="stable")
        user_idx = user_idx[order]
        item_idx = item_idx[order]
        boundaries = np.searchsorted(user_idx, np.unique(user_idx))
        boundaries = np.append(boundaries, len(user_idx))
        unique_users = np.unique(user_idx)
        result: dict[int, np.ndarray] = {}
        for i, user in enumerate(unique_users):
            result[int(user)] = item_idx[boundaries[i] : boundaries[i + 1]]
        return result
