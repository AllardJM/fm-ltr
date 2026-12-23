# rankfm-torch

A modern PyTorch reimplementation of [rankfm](https://github.com/etlundquist/rankfm):
Factorization Machines for collaborative-filtering ranking with implicit-feedback
user/item interaction data, trained via batched BPR/WARP loss with SGD.

Compared to the original (a single-sample, Cython-accelerated implementation):

- **PyTorch model**: batched, vectorized scoring and training; runs on CPU or CUDA.
- **Flexible data loading**: hold interactions fully in memory, or stream them in
  chunks from disk -- both Parquet and CSV are supported, including folders of
  multiple sharded files treated as one logical dataset.
- **Out-of-core training and inference**: fitting on a `ChunkedFileSource`
  automatically trains without ever materializing the interaction rows
  (bounded-memory shuffle buffer, per-batch negative sampling); `recommend`/
  `predict` can likewise process large user/pair sets in chunks and stream
  results straight to sharded Parquet/CSV.
- **Slim, portable checkpoints**: `save`/`load` persist a fitted model
  (weights, id indices, feature schema) without the underlying interaction
  data, and `fit_partial` works after reload.
- **Time-based splitting**: utilities for out-of-sample validation via a global
  cutoff or the standard per-user "leave-last-N-out" scheme, in-memory or
  disk-to-disk.
- **Cold-start scoring for brand-new users**: a user id never seen during
  training can still be scored/recommended-to at call time if you supply
  their side features, via `new_user_features` on `predict()`/`recommend()`.
- **Modern packaging**: fully typed, `@dataclass`-based configuration, managed
  with `uv`, targeting Python 3.10+.

## Installation

```bash
uv sync --extra dev
```

## Quickstart

```python
from rankfm_torch import RankFM

model = RankFM(factors=20, loss="warp", max_samples=20, learning_rate=0.1)
model.fit(interactions_train, epochs=20, verbose=True)

scores = model.predict(interactions_valid, cold_start="nan")
recs = model.recommend(valid_users, n_items=10, filter_previous=True, cold_start="drop")
```

See `rankfm_torch.evaluation` for ranking metrics (`hit_rate`, `reciprocal_rank`,
`discounted_cumulative_gain`, `precision`, `recall`, `diversity`) and
`rankfm_torch.splitting` for time-based train/validation splitting.

## Documentation

- [`docs/method.md`](docs/method.md) -- the model equation and how BPR/WARP
  training works, including what's exact vs. approximate relative to the
  original.
- [`docs/examples.md`](docs/examples.md) -- runnable examples: features,
  evaluation, time-based splitting, streaming/sharded data from disk,
  out-of-core streaming training, `fit_partial` (incl. partial feature
  updates), GPU usage, `save`/`load`, `exclude_items`, chunked/disk-streamed
  `recommend`/`predict`.
- `notebooks/` -- worked examples as Jupyter notebooks (to be added).

## Development

```bash
uv run pytest
uv run mypy src
uv run ruff check .
```

## Provenance

This is an independent reimplementation of the modeling approach described in
the original [rankfm](https://github.com/etlundquist/rankfm) library (Eric
Lundquist) and in Rendle's
[Factorization Machines](https://www.csie.ntu.edu.tw/~b97053/paper/Rendle2010FM.pdf)
paper. No code from the original project is included; see its `_rankfm.pyx`
and `rankfm.py` for the reference algorithm this port's tests validate
against. Released under the GPLv3, matching the original.
