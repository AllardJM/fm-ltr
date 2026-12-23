"""Shared fixtures: sample datasets mirroring rankfm/tests/test_rankfm.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# train interactions as pd.DataFrame of [int]
intx_train_pd_int = pd.DataFrame(
    [
        (1, 1),
        (1, 3),
        (1, 5),
        (2, 1),
        (2, 2),
        (2, 6),
        (3, 3),
        (3, 6),
        (3, 4),
    ],
    columns=["user_id", "item_id"],
    dtype=np.int32,
)

# train interactions as pd.DataFrame of [str]
intx_train_pd_str = pd.DataFrame(
    [
        ("X", "A"),
        ("X", "C"),
        ("X", "E"),
        ("Y", "A"),
        ("Y", "B"),
        ("Y", "F"),
        ("Z", "C"),
        ("Z", "F"),
        ("Z", "D"),
    ],
    columns=["user_id", "item_id"],
)

# train interactions as a np.ndarray
intx_train_np = np.array(
    [
        (1, 1),
        (1, 3),
        (1, 5),
        (2, 1),
        (2, 2),
        (2, 6),
        (3, 3),
        (3, 6),
        (3, 4),
    ]
)

# train interactions with an erroneous extra rating column
intx_train_pd_rating = pd.DataFrame(
    [
        (1, 1, 5),
        (1, 3, 2),
        (1, 5, 3),
        (2, 1, 2),
        (2, 2, 1),
        (2, 6, 4),
        (3, 3, 3),
        (3, 6, 4),
        (3, 4, 5),
    ],
    columns=["user_id", "item_id", "rating"],
    dtype=np.int32,
)

# valid interactions with disjoint user/items
intx_valid_disjoint = pd.DataFrame(
    [
        (1, 1),
        (1, 3),
        (1, 5),
        (2, 1),
        (2, 2),
        (2, 7),
        (4, 3),
        (4, 7),
        (4, 4),
    ],
    columns=["user_id", "item_id"],
    dtype=np.int32,
)

# user features
uf_pd_good = pd.DataFrame(
    [
        (1, 0, 1, 5, 3.14),
        (2, 1, 0, 6, 2.72),
        (3, 0, 0, 4, 1.62),
    ],
    columns=["user_id", "bin_1", "bin_2", "int", "cnt"],
)

uf_np_good = np.array(
    [
        (1, 0, 1, 5, 3.14),
        (2, 1, 0, 6, 2.72),
        (3, 0, 0, 4, 1.62),
    ]
)

uf_no_id = pd.DataFrame(
    [
        (0, 1, 5, 3.14),
        (1, 0, 6, 2.72),
        (0, 0, 4, 1.62),
    ],
    columns=["bin_1", "bin_2", "int", "cnt"],
)

uf_str_cols = pd.DataFrame(
    [
        (1, 0, 1, "A", 3.14),
        (2, 1, 0, "B", 2.72),
        (3, 0, 0, "C", 1.62),
    ],
    columns=["user_id", "bin_1", "bin_2", "str", "cnt"],
)

# item features
if_pd_good = pd.DataFrame(
    [
        (1, 0, 1, 5, 3.14),
        (2, 1, 0, 6, 2.72),
        (3, 0, 0, 4, 1.62),
        (4, 1, 1, 3, 1.05),
        (5, 1, 0, 6, 0.33),
        (6, 0, 0, 0, 0.00),
    ],
    columns=["item_id", "bin_1", "bin_2", "int", "cnt"],
)

if_np_good = np.array(
    [
        (1, 0, 1, 5, 3.14),
        (2, 1, 0, 6, 2.72),
        (3, 0, 0, 4, 1.62),
        (4, 1, 1, 3, 1.05),
        (5, 1, 0, 6, 0.33),
        (6, 0, 0, 0, 0.00),
    ]
)

if_no_id = pd.DataFrame(
    [
        (0, 1, 5, 3.14),
        (1, 0, 6, 2.72),
        (0, 0, 4, 1.62),
        (1, 1, 3, 1.05),
        (1, 0, 6, 0.33),
        (0, 0, 0, 0.00),
    ],
    columns=["bin_1", "bin_2", "int", "cnt"],
)

if_str_cols = pd.DataFrame(
    [
        (1, 0, 1, "A", 3.14),
        (2, 1, 0, "B", 2.72),
        (3, 0, 0, "C", 1.62),
        (4, 1, 1, "A", 1.05),
        (5, 1, 0, "F", 0.33),
        (6, 0, 0, "G", 0.00),
    ],
    columns=["item_id", "bin_1", "bin_2", "str", "cnt"],
)

train_users = np.array([1, 2, 3])
valid_users = np.array([1, 2, 4, 5])


@pytest.fixture
def sample_data() -> dict[str, object]:
    return {
        "intx_train_pd_int": intx_train_pd_int,
        "intx_train_pd_str": intx_train_pd_str,
        "intx_train_np": intx_train_np,
        "intx_train_pd_rating": intx_train_pd_rating,
        "intx_valid_disjoint": intx_valid_disjoint,
        "uf_pd_good": uf_pd_good,
        "uf_np_good": uf_np_good,
        "uf_no_id": uf_no_id,
        "uf_str_cols": uf_str_cols,
        "if_pd_good": if_pd_good,
        "if_np_good": if_np_good,
        "if_no_id": if_no_id,
        "if_str_cols": if_str_cols,
        "train_users": train_users,
        "valid_users": valid_users,
    }
