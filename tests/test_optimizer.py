"""The `optimizer` config option: defaults, per-optimizer learning rates, and that each
choice trains on both the in-memory and the streaming path."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from rankfm_torch.config import DEFAULT_LEARNING_RATES, RankFMConfig
from rankfm_torch.data.streaming import ChunkedFileSource
from rankfm_torch.rankfm import RankFM
from rankfm_torch.training import build_optimizer

OPTIMIZERS = ["adagrad", "sgd", "adam"]


@pytest.fixture
def interactions() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {"user_id": rng.integers(0, 60, 1500), "item_id": rng.integers(0, 40, 1500)}
    )
    return df.drop_duplicates().reset_index(drop=True)


def _epoch_losses(captured: str) -> list[float]:
    """Per-epoch training loss, recovered from `verbose=True` output."""
    return [-float(x) for x in re.findall(r"per-sample mean\): (-?[\d.]+)", captured)]


def test_default_optimizer_is_adagrad() -> None:
    config = RankFMConfig()
    assert config.optimizer == "adagrad"
    assert config.batch_size == 1024


def test_learning_rate_defaults_follow_the_optimizer() -> None:
    assert DEFAULT_LEARNING_RATES == {"adagrad": 0.05, "sgd": 0.1, "adam": 0.001}
    for name, rate in DEFAULT_LEARNING_RATES.items():
        config = RankFMConfig(optimizer=name)  # type: ignore[arg-type]
        assert config.learning_rate is None
        assert config.effective_learning_rate == rate


def test_explicit_learning_rate_overrides_the_default() -> None:
    config = RankFMConfig(optimizer="adagrad", learning_rate=0.2)
    assert config.effective_learning_rate == 0.2


def test_replacing_the_optimizer_picks_up_its_own_default_rate() -> None:
    config = replace(RankFMConfig(), optimizer="sgd")
    assert config.effective_learning_rate == 0.1


def test_unknown_optimizer_is_rejected() -> None:
    with pytest.raises(ValueError, match="optimizer"):
        RankFMConfig(optimizer="rmsprop")  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [0.0, -0.1, 1])
def test_bad_learning_rate_is_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="learning_rate"):
        RankFMConfig(learning_rate=bad)


@pytest.mark.parametrize(
    ("name", "expected"),
    [("adagrad", torch.optim.Adagrad), ("sgd", torch.optim.SGD), ("adam", torch.optim.Adam)],
)
def test_build_optimizer_returns_the_named_class(
    name: str, expected: type[torch.optim.Optimizer], interactions: pd.DataFrame
) -> None:
    model = RankFM(optimizer=name, factors=4, seed=0)
    model.fit(interactions, epochs=1)
    assert model.model is not None
    optimizer = build_optimizer(model.model, model.config)
    assert type(optimizer) is expected
    assert optimizer.param_groups[0]["lr"] == DEFAULT_LEARNING_RATES[name]


@pytest.mark.parametrize("name", OPTIMIZERS)
def test_each_optimizer_trains_in_memory(
    name: str, interactions: pd.DataFrame, capsys: pytest.CaptureFixture[str]
) -> None:
    model = RankFM(optimizer=name, factors=8, batch_size=64, seed=0)
    model.fit(interactions, epochs=8, verbose=True)
    losses = _epoch_losses(capsys.readouterr().out)

    assert len(losses) == 8
    assert losses[-1] < losses[0]
    assert model.model is not None
    assert all(torch.isfinite(p).all() for p in model.model.parameters())


@pytest.mark.parametrize("name", OPTIMIZERS)
def test_each_optimizer_trains_streaming(
    name: str, interactions: pd.DataFrame, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "train.parquet"
    interactions.to_parquet(path, index=False)
    source = ChunkedFileSource(
        path=path, format="parquet", user_col="user_id", item_col="item_id", chunk_size=200
    )
    model = RankFM(optimizer=name, factors=8, batch_size=64, seed=0)
    model.fit(source, epochs=8, verbose=True)
    losses = _epoch_losses(capsys.readouterr().out)

    assert len(losses) == 8
    assert losses[-1] < losses[0]
    assert model.model is not None
    assert all(torch.isfinite(p).all() for p in model.model.parameters())


def test_untouched_embeddings_do_not_move_under_adagrad(interactions: pd.DataFrame) -> None:
    """Adagrad has no momentum, so a user absent from a `fit_partial` batch keeps its factors."""
    model = RankFM(optimizer="adagrad", factors=4, seed=0)
    model.fit(interactions, epochs=1)
    assert model.model is not None and model.dataset is not None
    before = model.model.v_u.detach().clone()

    one_user = interactions[interactions["user_id"] == interactions["user_id"].iloc[0]]
    model.fit_partial(one_user, epochs=1)

    user_row = int(model.dataset.user_index.to_index(one_user["user_id"].to_numpy()[:1])[0])
    moved = (model.model.v_u.detach() != before).any(dim=1)
    assert bool(moved[user_row])
    assert int(moved.sum()) == 1


def test_checkpoint_written_before_the_optimizer_option_loads_as_sgd(
    interactions: pd.DataFrame, tmp_path: Path
) -> None:
    model = RankFM(factors=4, seed=0)
    model.fit(interactions, epochs=1)
    path = tmp_path / "old.pt"
    model.save(path)

    # rewrite the file the way it looked before `optimizer` existed: no such
    # attribute on the pickled config, and the SGD-era learning rate stored
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint["config"].__dict__
    del state["optimizer"]
    state["learning_rate"] = 0.1
    del checkpoint["optimizer_state"]
    torch.save(checkpoint, path)

    reloaded = RankFM.load(path)
    assert reloaded.config.optimizer == "sgd"
    assert reloaded.config.effective_learning_rate == 0.1
    # no saved optimizer state to restore: it gets a fresh optimizer and can keep training
    assert isinstance(reloaded.optimizer, torch.optim.SGD)
    reloaded.fit_partial(interactions, epochs=1)


def test_saved_model_keeps_its_optimizer(interactions: pd.DataFrame, tmp_path: Path) -> None:
    model = RankFM(optimizer="adam", factors=4, seed=0)
    model.fit(interactions, epochs=1)
    path = tmp_path / "m.pt"
    model.save(path)
    assert RankFM.load(path).config.optimizer == "adam"


def _accumulated(model: RankFM) -> dict[str, torch.Tensor]:
    """Adagrad's per-parameter running sum of squared gradients, keyed by parameter name."""
    assert model.model is not None and model.optimizer is not None
    return {
        name: model.optimizer.state[param]["sum"].detach().clone()
        for name, param in model.model.named_parameters()
    }


def test_fit_partial_continues_the_optimizer_history(interactions: pd.DataFrame) -> None:
    model = RankFM(optimizer="adagrad", factors=4, seed=0)
    model.fit(interactions, epochs=2)
    optimizer = model.optimizer
    before = _accumulated(model)
    assert float(before["v_i"].sum()) > 0.0

    model.fit_partial(interactions, epochs=1)

    assert model.optimizer is optimizer
    after = _accumulated(model)
    for name in before:
        # a running sum of squares only grows; a restarted history would have dropped
        assert bool((after[name] >= before[name]).all()), name
    assert float(after["v_i"].sum()) > float(before["v_i"].sum())


def test_streaming_fit_partial_continues_the_optimizer_history(
    interactions: pd.DataFrame, tmp_path: Path
) -> None:
    path = tmp_path / "train.parquet"
    interactions.to_parquet(path, index=False)
    source = ChunkedFileSource(
        path=path, format="parquet", user_col="user_id", item_col="item_id", chunk_size=200
    )
    model = RankFM(optimizer="adagrad", factors=4, seed=0)
    model.fit(source, epochs=2)
    optimizer = model.optimizer
    before = _accumulated(model)

    model.fit_partial(source, epochs=1)

    assert model.optimizer is optimizer
    assert float(_accumulated(model)["v_i"].sum()) > float(before["v_i"].sum())


def test_fit_starts_a_fresh_optimizer(interactions: pd.DataFrame) -> None:
    model = RankFM(optimizer="adagrad", factors=4, seed=0)
    model.fit(interactions, epochs=3)
    first = model.optimizer
    heavy = float(_accumulated(model)["v_i"].sum())

    model.fit(interactions, epochs=1)

    assert model.optimizer is not first
    assert float(_accumulated(model)["v_i"].sum()) < heavy


@pytest.mark.parametrize("name", OPTIMIZERS)
def test_save_load_restores_the_optimizer_state(
    name: str, interactions: pd.DataFrame, tmp_path: Path
) -> None:
    model = RankFM(optimizer=name, factors=4, seed=0)
    model.fit(interactions, epochs=2)
    path = tmp_path / "m.pt"
    model.save(path)
    reloaded = RankFM.load(path)

    assert model.optimizer is not None and reloaded.optimizer is not None
    assert model.model is not None and reloaded.model is not None
    assert type(reloaded.optimizer) is type(model.optimizer)
    saved_params = dict(model.model.named_parameters())
    for param_name, param in reloaded.model.named_parameters():
        expected = model.optimizer.state.get(saved_params[param_name], {})
        restored = reloaded.optimizer.state.get(param, {})
        assert expected.keys() == restored.keys(), param_name
        for key, value in expected.items():
            if isinstance(value, torch.Tensor):
                assert torch.equal(value, restored[key]), (param_name, key)
            else:
                assert value == restored[key], (param_name, key)

    reloaded.fit_partial(interactions, epochs=1)
    assert all(torch.isfinite(p).all() for p in reloaded.model.parameters())


def test_reloaded_adagrad_history_keeps_growing(interactions: pd.DataFrame, tmp_path: Path) -> None:
    model = RankFM(optimizer="adagrad", factors=4, seed=0)
    model.fit(interactions, epochs=2)
    path = tmp_path / "m.pt"
    model.save(path)
    reloaded = RankFM.load(path)
    before = _accumulated(reloaded)
    assert float(before["v_i"].sum()) > 0.0

    reloaded.fit_partial(interactions, epochs=1)

    after = _accumulated(reloaded)
    for name in before:
        assert bool((after[name] >= before[name]).all()), name
