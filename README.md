# rankfm-torch

A modern PyTorch reimplementation of [rankfm](https://github.com/etlundquist/rankfm):
Factorization Machines for collaborative-filtering ranking with implicit-feedback
user/item interaction data, trained via batched BPR/WARP loss with Adagrad
(the default), SGD or Adam.

Compared to the original (a single-sample, Cython-accelerated implementation):

- **PyTorch model**: batched, vectorized scoring and training; runs on CPU or CUDA.
- **Flexible data loading**: hold interactions fully in memory, or stream them in
  chunks from disk -- both Parquet and CSV are supported, including folders of
  multiple sharded files treated as one logical dataset.
- **Out-of-core training and inference**: fitting on a `ChunkedFileSource`
  automatically trains without ever materializing the interaction rows
  (bounded-memory shuffle buffer, per-batch negative sampling); `recommend`/
  `score` can likewise process large user sets in batches and write
  results straight to sharded Parquet/CSV.
- **One inference interface, however the model was trained**: `score` ranks a
  list of items you give it for each user; `recommend` returns the top k,
  leaving out any items you pass with the user. Both read the same table (a
  user id and a list of item ids), so in-memory, streaming and reloaded models
  behave identically.
- **Slim, portable checkpoints**: `save`/`load` persist a fitted model
  (weights, id indices, feature schema, optimizer state) without the
  underlying interaction data, and `fit_partial` resumes after reload where
  training stopped.
- **Choice of optimizer**: Adagrad by default, so users and items that appear
  rarely still learn at large batch sizes; plain SGD (the original's update
  rule) and Adam are one setting away.
- **Most-popular baseline**: `MostPopular` / `most_popular_items` give the
  non-personalized reference to judge a model against, with the same
  `recommend()` / `score()` interface as the model.
- **Time-based splitting**: utilities for out-of-sample validation via a global
  cutoff or the standard per-user "leave-last-N-out" scheme, in-memory or
  disk-to-disk.
- **Features at inference**: pass `user_features` / `item_features` to
  `score()`/`recommend()` to score a user or an item never seen during
  training from its side features alone, or to replace a known id's stored
  feature values for one call.
- **Modern packaging**: fully typed, `@dataclass`-based configuration, managed
  with `uv`, targeting Python 3.10+.

## Installation

```bash
uv sync --extra dev
```

## Quickstart

```python
from rankfm_torch import RankFM

model = RankFM(factors=20, loss="warp", max_samples=20)  # optimizer="adagrad" by default
model.fit(interactions_train, epochs=20, verbose=True)

from rankfm_torch import items_by_user

history = items_by_user(interactions_train)       # one row per user: user id, list of items
recs = model.recommend(history, n_items=10)       # top 10, leaving out what each user has
ranked = model.score(items_by_user(interactions_valid))  # rank a given list per user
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
  updates), GPU usage, `save`/`load`, the user + item-list input table,
  features at inference (new users, new items), batched/disk-written
  `recommend`/`score`, choosing a `sample_weight` (counts, dampening,
  recency, with the trade-offs of each), choosing an `optimizer`, and the
  most-popular baseline (`MostPopular`, `most_popular_items`) to judge a
  model against.
- [`notebooks/instacart.ipynb`](notebooks/instacart.ipynb) -- a worked example
  on the Instacart grocery data: one weighted row per (user, product) pair,
  an in-memory fit and an out-of-core fit compared on the same test orders,
  with timings and a save/reload round trip.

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
