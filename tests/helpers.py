"""Small helpers shared by tests."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from rankfm_torch import items_by_user


def pair_scores(model: Any, pairs: Any, **kwargs: Any) -> np.ndarray:
    """One score per `[user_id, item_id]` row of `pairs`, in row order, via `model.score`.

    Unknown users/items come back as NaN. `pairs` must not repeat a (user, item).
    """
    arr = pairs.to_numpy() if isinstance(pairs, pd.DataFrame) else np.asarray(pairs)
    df = pd.DataFrame({"user_id": arr[:, 0], "item_id": arr[:, 1]})
    ranked = model.score(items_by_user(df), **kwargs)
    scored = ranked[["user_id", "item_id", "score"]]
    merged = df.merge(scored, on=["user_id", "item_id"], how="left")
    return merged["score"].to_numpy(dtype=np.float32)
