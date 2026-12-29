"""Features passed to `score`/`recommend` at call time: overrides for known ids and
feature-only scoring for users and items the model never trained on."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from rankfm_torch import RankFM


@pytest.fixture
def setup() -> tuple[RankFM, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(11)
    rows = [(u, int(i)) for u in range(20) for i in rng.choice(15, size=5, replace=False)]
    interactions = pd.DataFrame(rows, columns=["user_id", "item_id"])
    user_features = pd.DataFrame(
        {"user_id": range(20), "f1": rng.normal(size=20), "f2": rng.normal(size=20)}
    )
    item_features = pd.DataFrame(
        {
            "item_id": range(15),
            "g1": rng.normal(size=15),
            "g2": rng.normal(size=15),
            "g3": rng.normal(size=15),
        }
    )
    model = RankFM(factors=5, loss="warp", max_samples=5, seed=0)
    model.fit(interactions, user_features=user_features, item_features=item_features, epochs=5)
    return model, interactions, user_features, item_features


ALL_ITEMS = list(range(15))


def _table(users: list[int], items: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"user_id": users, "items": [items for _ in users]})


def _scores(out: pd.DataFrame, user: int) -> dict[int, float]:
    part = out[out["user_id"] == user]
    return dict(zip(part["item_id"].tolist(), part["score"].tolist(), strict=True))


def test_passing_stored_values_back_changes_nothing(setup) -> None:
    model, _, user_features, item_features = setup
    data = _table([0, 5, 9], ALL_ITEMS)
    plain = model.score(data)
    again = model.score(data, user_features=user_features, item_features=item_features)
    assert plain["item_id"].tolist() == again["item_id"].tolist()
    np.testing.assert_allclose(plain["score"], again["score"], rtol=1e-5, atol=1e-6)

    recs = model.recommend([0, 5, 9], n_items=4)
    recs_again = model.recommend(
        [0, 5, 9], n_items=4, user_features=user_features, item_features=item_features
    )
    assert recs.equals(recs_again)


def test_user_override_changes_only_that_user_and_not_the_model(setup) -> None:
    model, _, _, _ = setup
    assert model.model is not None
    before = model.model.x_uf.clone()
    data = _table([0, 5], ALL_ITEMS)
    plain = model.score(data)
    changed = model.score(
        data, user_features=pd.DataFrame({"user_id": [0], "f1": [4.0], "f2": [-4.0]})
    )

    assert _scores(plain, 5) == _scores(changed, 5)
    assert _scores(plain, 0) != _scores(changed, 0)
    assert torch.equal(before, model.model.x_uf)
    pd.testing.assert_frame_equal(plain, model.score(data))


def test_item_override_changes_only_that_item_and_not_the_model(setup) -> None:
    model, _, _, _ = setup
    assert model.model is not None
    before = model.model.x_if.clone()
    data = _table([0], ALL_ITEMS)
    plain = _scores(model.score(data), 0)
    override = pd.DataFrame({"item_id": [3], "g1": [5.0], "g2": [5.0], "g3": [-5.0]})
    changed = _scores(model.score(data, item_features=override), 0)

    assert changed[3] != plain[3]
    for item in ALL_ITEMS:
        if item != 3:
            assert changed[item] == pytest.approx(plain[item], rel=1e-5, abs=1e-6)
    assert torch.equal(before, model.model.x_if)


def test_unknown_item_is_scored_from_its_features(setup) -> None:
    """score(u, new item) = x_if . w_if + (x_if @ v_if) . v_u  (no item bias, no item vector)."""
    model, _, _, _ = setup
    assert model.model is not None and model.dataset is not None
    x_new = np.array([0.7, -1.1, 0.4], dtype=np.float32)
    new_item = pd.DataFrame(
        {"item_id": [777], "g1": [x_new[0]], "g2": [x_new[1]], "g3": [x_new[2]]}
    )

    out = model.score(_table([4], [0, 777, 1]), item_features=new_item)
    got = _scores(out, 4)[777]

    m = model.model
    u = int(model.dataset.user_index.to_index(np.array([4]))[0])
    x = torch.from_numpy(x_new)
    with torch.no_grad():
        expected = float(x @ m.w_if + (x @ m.v_if) @ m.v_u[u])
    assert got == pytest.approx(expected, rel=1e-5, abs=1e-6)
    assert out["rank"].notna().all() and sorted(out["rank"].tolist()) == [1, 2, 3]


def test_unknown_item_without_features_stays_unscored(setup) -> None:
    model, _, _, _ = setup
    out = model.score(_table([4], [0, 777]))
    assert np.isnan(_scores(out, 4)[777])


def test_unknown_item_can_be_recommended(setup) -> None:
    model, _, _, _ = setup
    assert model.model is not None
    # give the new item features that line up with the item-feature weights so it scores high
    with torch.no_grad():
        direction = torch.sign(model.model.w_if).numpy() * 1000.0
    new_item = pd.DataFrame(
        {"item_id": [777], "g1": [direction[0]], "g2": [direction[1]], "g3": [direction[2]]}
    )
    plain = model.recommend(list(range(20)), n_items=15)
    recs = model.recommend(list(range(20)), n_items=16, item_features=new_item)

    assert 777 not in set(plain.to_numpy().ravel().tolist())
    assert (recs == 777).any(axis=1).all()  # 16 candidates now exist for every user
    # and it can be excluded like any other item
    excl = pd.DataFrame({"user_id": [0], "items": [[777]]})
    assert 777 not in model.recommend(excl, n_items=15, item_features=new_item).loc[0].tolist()


def test_unknown_user_is_scored_from_features(setup) -> None:
    """score(new user, i) = w_i + x_if[i] . w_if + (x_uf @ v_uf) . v_i  (the v_u = 0 case)."""
    model, _, _, _ = setup
    assert model.model is not None and model.dataset is not None
    x_new = np.array([0.4, -1.2], dtype=np.float32)
    new_user = pd.DataFrame({"user_id": [9999], "f1": [x_new[0]], "f2": [x_new[1]]})

    out = model.score(_table([9999], ALL_ITEMS), user_features=new_user)
    got = _scores(out, 9999)

    m = model.model
    x = torch.from_numpy(x_new)
    with torch.no_grad():
        expected = (m.w_i + m.x_if @ m.w_if + m.v_i @ (x @ m.v_uf)).numpy()
    item_pos = model.dataset.item_index.to_index(np.array(ALL_ITEMS)).astype(int)
    for item, pos in zip(ALL_ITEMS, item_pos, strict=True):
        assert got[item] == pytest.approx(float(expected[pos]), rel=1e-5, abs=1e-6)

    recs = model.recommend([0, 9999, 8888], n_items=5, user_features=new_user)
    assert recs.loc[9999].notna().all() and recs.loc[8888].isna().all()
    dropped = model.recommend([0, 9999, 8888], n_items=5, user_features=new_user, cold_start="drop")
    assert set(dropped.index) == {0, 9999}


def test_unknown_user_with_unknown_item(setup) -> None:
    """Neither side has learned weights: only the item-feature linear term is left."""
    model, _, _, _ = setup
    assert model.model is not None
    new_user = pd.DataFrame({"user_id": [9999], "f1": [0.4], "f2": [-1.2]})
    x_new = np.array([0.7, -1.1, 0.4], dtype=np.float32)
    new_item = pd.DataFrame(
        {"item_id": [777], "g1": [x_new[0]], "g2": [x_new[1]], "g3": [x_new[2]]}
    )

    out = model.score(_table([9999], [777]), user_features=new_user, item_features=new_item)
    with torch.no_grad():
        expected = float(torch.from_numpy(x_new) @ model.model.w_if)
    assert out["score"].iloc[0] == pytest.approx(expected, rel=1e-5, abs=1e-6)


def test_wrong_column_count_raises(setup) -> None:
    model, _, _, _ = setup
    data = _table([0], ALL_ITEMS)
    with pytest.raises(ValueError, match="column"):
        model.score(data, user_features=pd.DataFrame({"user_id": [0], "f1": [1.0]}))
    with pytest.raises(ValueError, match="column"):
        model.recommend([0], item_features=pd.DataFrame({"item_id": [0], "g1": [1.0]}))


def test_duplicate_ids_raise(setup) -> None:
    model, _, _, _ = setup
    dup = pd.DataFrame({"user_id": [0, 0], "f1": [1.0, 2.0], "f2": [1.0, 2.0]})
    with pytest.raises(ValueError, match="duplicate"):
        model.recommend([0], user_features=dup)


def test_features_for_a_model_fit_without_them_raise() -> None:
    interactions = pd.DataFrame({"user_id": [1, 1, 2, 2], "item_id": [10, 11, 10, 12]})
    model = RankFM(factors=2, seed=0).fit(interactions, epochs=1)
    with pytest.raises(ValueError, match="fit without user features"):
        model.recommend([1], user_features=pd.DataFrame({"user_id": [1], "f1": [1.0]}))
    with pytest.raises(ValueError, match="fit without item features"):
        model.score(
            pd.DataFrame({"user_id": [1], "items": [[10]]}),
            item_features=pd.DataFrame({"item_id": [10], "g1": [1.0]}),
        )
