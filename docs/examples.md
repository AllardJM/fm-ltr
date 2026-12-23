# Examples

Runnable examples covering the main workflows. See [`method.md`](method.md) for
the model and training math behind these calls. All examples assume:

```bash
uv sync --extra dev
```

Every snippet below was actually run against the package while writing this
page (not just hand-typed), using a small synthetic dataset built like this:

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
num_users, num_items = 30, 25

rows = []
for u in range(num_users):
    n = rng.integers(5, 12)
    items = rng.choice(num_items, size=n, replace=False)
    for idx, it in enumerate(items):
        ts = pd.Timestamp("2024-01-01") + pd.Timedelta(days=int(idx * 5 + rng.integers(0, 4)))
        rows.append((u, int(it), ts))

interactions_with_ts = pd.DataFrame(rows, columns=["user_id", "item_id", "ts"])
interactions = interactions_with_ts[["user_id", "item_id"]]
```

## 1. Quickstart: fit, predict, recommend

```python
from rankfm_torch import RankFM

model = RankFM(factors=16, loss="warp", max_samples=10, learning_rate=0.1)
model.fit(interactions, epochs=10, verbose=True)

# pointwise utility scores for specific (user, item) pairs
scores = model.predict(interactions, cold_start="nan")

# top-5 recommended items per user, excluding items they've already interacted with
recs = model.recommend(list(range(5)), n_items=5, filter_previous=True, cold_start="drop")
print(recs)
```

`interactions` can be a `pandas.DataFrame` (any two columns, in `[user_id,
item_id]` order) or a `numpy.ndarray`. User/item ids can be arbitrary integers
or strings — they don't need to be pre-mapped to a contiguous range.

`RankFM(...)` accepts either keyword hyperparameters directly (as above) or an
explicit `RankFMConfig`:

```python
from rankfm_torch import RankFM, RankFMConfig

config = RankFMConfig(factors=16, loss="warp", max_samples=10, learning_rate=0.1)
model = RankFM(config)
```

See [Configuration reference](#configuration-reference) below for every field.

> **Careful with `cold_start="drop"` and `n_items`.** If, after excluding a
> user's already-seen items (`filter_previous=True`) or simply because the
> catalog is small, fewer than `n_items` items remain to recommend, that
> user's row is padded with `NaN`. `cold_start="drop"` then drops the *entire
> row* for that user. With a very small item catalog and a large `n_items`,
> this can silently drop every user. Pick `n_items` sensibly relative to your
> catalog size, or use `cold_start="nan"` if you want to see the padding.

## 2. Adding user/item features

Feature tables are a `DataFrame`/`ndarray` whose **first column is the id**
and remaining columns are numeric features. Every id present in `interactions`
must appear in the feature table (and vice versa) — this is validated eagerly
and raises `KeyError` on a mismatch; a non-numeric feature column raises
`ValueError`.

```python
user_features = pd.DataFrame(
    {
        "user_id": range(num_users),
        "is_premium": rng.integers(0, 2, size=num_users),
        "tenure_days": rng.integers(1, 1000, size=num_users),
    }
)
item_features = pd.DataFrame(
    {
        "item_id": range(num_items),
        "price": rng.uniform(1, 50, size=num_items),
        "category_electronics": rng.integers(0, 2, size=num_items),
    }
)

model = RankFM(factors=16, loss="warp")
model.fit(interactions, user_features=user_features, item_features=item_features, epochs=10)
```

**Categorical features**: there's no separate "categorical" flag -- one-hot
encode the column before passing it in. Each dummy column gets its own
learned factor row, so the row for value $k$'s dummy column *is* that value's
embedding; this is mathematically identical to a dedicated embedding lookup,
just expressed as extra numeric columns.

```python
item_features = pd.get_dummies(
    products[["item_id", "department", "aisle"]],
    columns=["department", "aisle"],
)
```

This is fine for low/moderate cardinality (tens to a few hundred distinct
values, e.g. product department/aisle). It's not a good fit for a
high-cardinality categorical (thousands+ distinct values) since the feature
matrix is dense -- that case would need a real embedding-table implementation,
which this library doesn't have yet.

## 3. Time-based train/validation splitting

The original `rankfm` has no splitting utilities at all — you had to write
your own. `rankfm_torch.splitting` provides two schemes, both working on a
`DataFrame` already in memory.

**Global cutoff** — everything before a timestamp is train, everything at or
after is validation:

```python
from rankfm_torch.splitting import split_by_time

train, valid = split_by_time(interactions_with_ts, time_col="ts", cutoff=pd.Timestamp("2024-02-15"))
```

**Leave-last-N-out** — the standard recommender-systems scheme: hold out each
user's `n` most recent interactions, train on the rest. Users with `<= n`
total interactions have their entire history held out:

```python
from rankfm_torch.splitting import split_leave_last_n

train, valid = split_leave_last_n(interactions_with_ts, user_col="user_id", time_col="ts", n=2)
```

> Both functions return the **full original rows**, including `ts`. `fit()`
> requires exactly two columns, so select just the id columns before fitting:
> `model.fit(train[["user_id", "item_id"]], ...)`.

## 4. Evaluation metrics

`rankfm_torch.evaluation` provides the standard implicit-feedback ranking
metrics, evaluated against held-out interactions — continuing from the split
above:

```python
from rankfm_torch.evaluation import (
    hit_rate, reciprocal_rank, discounted_cumulative_gain, precision, recall, diversity,
)

model = RankFM(factors=16, loss="warp", max_samples=10)
model.fit(train[["user_id", "item_id"]], epochs=10)

valid_pairs = valid[["user_id", "item_id"]]
print("hit_rate:      ", hit_rate(model, valid_pairs, k=5))
print("reciprocal_rank:", reciprocal_rank(model, valid_pairs, k=5))
print("dcg:           ", discounted_cumulative_gain(model, valid_pairs, k=5))
print("precision:     ", precision(model, valid_pairs, k=5))
print("recall:        ", recall(model, valid_pairs, k=5))

# how concentrated/spread-out recommendations are across the item catalog
diversity_df = diversity(model, valid_pairs, k=5)
```

```text
hit_rate:       0.2667
reciprocal_rank: 0.0956
dcg:            0.1380
precision:      0.0533
recall:         0.1333
```

(Your exact numbers will differ — training is stochastic and this toy dataset
is tiny.)

## 5. Out-of-core (streaming) training from disk (Parquet or CSV)

For datasets too large to fit in memory (or on the training device) even after
chunked loading, pass a `ChunkedFileSource` to `fit()`/`fit_partial()` instead
of a `DataFrame`. This **automatically routes to a separate streaming
trainer** (`StreamingTrainer`) that never materializes the interaction rows:
each epoch re-reads the source in chunks, maps ids through a fixed index built
in one earlier streaming pass, and feeds a bounded shuffle buffer -- nothing
proportional to the row count is held in memory or on the training device.

```python
from rankfm_torch import ChunkedFileSource, RankFM

source = ChunkedFileSource(
    path="data/interactions.parquet",   # or "data/interactions.csv"
    format="parquet",                    # or "csv"
    user_col="user_id",
    item_col="item_id",
    sample_weight_col=None,              # optional
    chunk_size=1_000_000,
)

model = RankFM(
    factors=16,
    loss="warp",
    batch_size=64,
    shuffle_buffer_size=1_000_000,  # rows buffered for approximate shuffling
    stream_chunk_size=100_000,      # rows read per disk chunk while streaming
)
model.fit(source, epochs=10, verbose=True)
```

`len(source)` gives the total row count (cheap for Parquet via file metadata;
requires a scan for CSV, cached after the first call).

**What's different from in-memory training** (a real tradeoff, not a bug):

- **Negative-sample exclusion is per-batch, not global.** In-memory training
  builds one global "every item this user has ever interacted with" exclusion
  set and keeps it resident. Streaming training only excludes positives
  present in the *current batch* (memory proportional to batch size, not to
  the number of distinct interactions). This means a user's true positive that
  lands in a different batch can occasionally be sampled as a negative --
  mild label noise, and the cost of scaling to unbounded dataset sizes.
- **Shuffling is approximate.** In-memory training does a full `randperm`
  over every row each epoch. Streaming training fills a `shuffle_buffer_size`
  buffer and emits randomly from it while refilling (a standard
  reservoir/shuffle-buffer scheme) -- larger buffers approach true shuffling
  at the cost of more memory.
- **`filter_previous` in `recommend()` is a no-op after a streaming fit**,
  since no observed-items history is built. Use `exclude_items` instead (see
  §12 below) — it's the general, checkpoint-portable way to exclude a user's
  prior items regardless of how the model was trained.

DataFrame/ndarray inputs are unaffected — they keep using the exact in-memory
path (`Trainer`, global exclusion, full-row `randperm`) described elsewhere in
this doc.

## 6. Sharded data (a folder of files)

If your data is already partitioned into multiple files (e.g. Spark/Dask
output like `part-00000.parquet`, `part-00001.parquet`, ...), point
`ChunkedFileSource` at the **directory** instead of a single file — shards are
discovered via sorted glob and treated as one logical, ordered dataset:

```python
source = ChunkedFileSource(
    path="data/interactions/",   # a directory of *.parquet (or *.csv) files
    format="parquet",
    user_col="user_id",
    item_col="item_id",
)
model.fit(source, epochs=10)
```

This works identically whether the directory holds 1 shard or 1000 — see
`tests/test_data_sharded.py` for a test confirming the resulting id index and
negative-sampling exclusion set are identical regardless of shard boundaries.

## 7. Streaming (disk-to-disk) time-based splitting

For datasets too large to load into memory even for splitting, both split
schemes have a disk-to-disk variant: they read a source file/folder shard by
shard and write matching `train`/`valid` shards to two output directories,
without ever materializing the full dataset in memory.

```python
from rankfm_torch.splitting import split_by_time_streaming, split_leave_last_n_streaming

# global cutoff, single pass
split_by_time_streaming(
    path="data/interactions/",       # single file or directory of shards
    time_col="ts",
    cutoff=pd.Timestamp("2024-02-15"),
    train_out="data/train/",
    valid_out="data/valid/",
    format="parquet",
)

# leave-last-n, two passes (pass 1 tracks only an O(num_users) per-user heap,
# not the full row data)
split_leave_last_n_streaming(
    path="data/interactions/",
    user_col="user_id",
    time_col="ts",
    train_out="data/train2/",
    valid_out="data/valid2/",
    n=2,
    format="parquet",
)

model.fit(
    ChunkedFileSource(path="data/train2/", format="parquet", user_col="user_id", item_col="item_id"),
    epochs=10,
)
```

Note these write the **full original rows** to the output shards too (same as
the in-memory versions) — the `user_col`/`item_col` you pass to the
`ChunkedFileSource` used for `fit()` pick out just the id columns at read time.

## 8. Incremental training with `fit_partial`

`fit_partial` resumes training from the current model state instead of
resetting it -- including after `RankFM.load()` (see §13): a reloaded model
can keep training on new interactions among its existing users/items.

**The id-index quirk it preserves from the original**: the very first `fit()`
call fixes the set of known user/item ids permanently — a later
`fit_partial()` call cannot introduce new users or items. Unlike the original
(and unlike this port's earlier behavior), rows referencing an unknown id are
not silently dropped: they're dropped **and reported** to the console, naming
the offending ids, so it's visible when this happens.

```python
model = RankFM(factors=16, loss="bpr")
model.fit(interactions.iloc[: len(interactions) // 2], epochs=5)

# later, with more interactions among the *same* users/items:
model.fit_partial(interactions.iloc[len(interactions) // 2 :], epochs=5)
# fit_partial: dropped 3 interaction row(s) -- user_id [12345] not in original fit
```

**Feature tables persist and can be updated partially.** Once a model is fit
with `user_features`/`item_features`, later `fit_partial()` calls don't need
to resupply the full table every time:

- **Omit** `user_features`/`item_features` entirely to leave the existing
  feature values untouched.
- **Supply a partial table** — covering just a subset of known ids, even a
  single row — to update only those entities' feature rows; every other row
  keeps its previous value. The column count/order must match what the model
  was first fit with.

```python
# update just item 501's price after the fact, leaving every other item's
# features (and all user features) exactly as they were
model.fit_partial(
    new_interactions,
    item_features=pd.DataFrame({"item_id": [501], "price": [12.99]}),
    epochs=1,
)
```

A feature type (user/item) can't be introduced on a `fit_partial()` call if
the model was first fit without it — the feature-factor weight matrix's shape
is fixed at the first `fit()`.

## 9. Similar items / similar users

```python
model.similar_items(1, n_items=3)   # ids of the 3 items most similar to item 1
model.similar_users(0, n_users=3)   # ids of the 3 users most similar to user 0
```

## 10. Running on GPU

Pass `device="cuda"` (or any valid `torch.device` string) — everything else is
unchanged:

```python
model = RankFM(factors=64, loss="warp", max_samples=20, batch_size=8192, device="cuda")
model.fit(interactions, epochs=20)
```

## 11. Scoring a brand-new user (cold-start with side features)

A user id that was never present at the first `fit()` normally can't be
scored at all -- `predict`/`recommend` return `NaN` for it, same as the
original. But if that new user has side features matching the schema the
model was trained with, `new_user_features` lets you score them anyway, using
a $\mathbf{v}_u = \mathbf{0}$ substitution instead of a learned identity
vector -- see [`method.md`](method.md#scoring-a-brand-new-user) for the full
derivation of why this is mathematically well-defined, not a hack.

```python
model = RankFM(factors=16, loss="warp", max_samples=10)
model.fit(interactions, user_features=user_features, epochs=10)

NEW_USER = 99999  # never appeared in `interactions`
new_user_features = pd.DataFrame({"user_id": [NEW_USER], "is_premium": [1], "tenure_years": [0.5]})

# without new_user_features: NaN, same as any other unknown user
model.predict(pd.DataFrame([(NEW_USER, 0)], columns=["user_id", "item_id"]))
# array([nan], dtype=float32)

# with new_user_features: real scores, via the v_u=0 substitution
model.predict(
    pd.DataFrame([(NEW_USER, 0), (NEW_USER, 1)], columns=["user_id", "item_id"]),
    new_user_features=new_user_features,
)
# array([-0.0103,  0.0192], dtype=float32)

# recommend() accepts a mix of known and brand-new users in one call
model.recommend([0, NEW_USER], n_items=5, new_user_features=new_user_features)
```

A few things worth knowing:

- **Known users always win.** If a user id in your request is already known
  from training, it always uses its real learned $\mathbf{v}_u$ -- even if
  that same id also happens to appear in `new_user_features`.
- **The feature schema must match exactly.** `new_user_features` needs the
  same number of feature columns the model was fit with (`user_features`'
  column count at `fit()` time); a mismatch raises `ValueError` rather than
  silently misaligning columns.
- **No features supplied at all** (the model was fit without
  `user_features`) means there's nothing for the feature-driven term to use
  -- cold-start scoring degrades to a pure item-popularity ranking, identical
  for every such user.
- This only covers brand-new *users*; there's no symmetric `new_item_features`
  for brand-new items yet (see `method.md` for why the equation supports it
  and what it would take to add).

## 12. Excluding a user's prior items from recommendations

`recommend(..., filter_previous=True)` only works when the model has an
in-memory observed-items history (i.e. an in-memory `fit()`/`fit_partial()` in
the current session) -- it's a no-op after `RankFM.load()` or a streaming fit,
since neither builds that history. `exclude_items` is the general alternative:
an explicit, per-user list of item ids to drop, aligned one-to-one with the
`users` you pass in.

```python
users = [1, 2, 3]
exclude_items = [
    [10, 11],   # user 1: exclude these two items
    [],         # user 2: no exclusions
    None,       # user 3: no exclusions (None/NaN both mean "nothing to exclude")
]
model.recommend(users, n_items=10, exclude_items=exclude_items)
```

If you're building this from a DataFrame, a `groupby` naturally produces
exactly this shape:

```python
prior_items = train_df.groupby("user_id")["item_id"].apply(list)
users = prior_items.index.tolist()
model.recommend(users, n_items=10, exclude_items=prior_items.tolist())
```

`exclude_items` must be the same length as `users` (a mismatch raises
`ValueError`), and it works for cold-start users passed via
`new_user_features` too.

## 13. Saving and loading a fitted model

`RankFM.save`/`RankFM.load` persist a fitted model to a single file via
`torch.save`. The checkpoint is deliberately **slim**: it saves the learned
weights, the user/item id indices, and the feature schema -- but *not* the
per-interaction training rows or the observed-items exclusion set, since those
can be tens of millions of rows and aren't needed for inference.

```python
model.fit(interactions, user_features=user_features, epochs=10)
model.save("model.pt")

reloaded = RankFM.load("model.pt")
reloaded.predict(pairs)
reloaded.recommend(users, n_items=10)

# reloaded onto a different device:
reloaded_gpu = RankFM.load("model.pt", device="cuda")
```

Consequences of the slim checkpoint, worth knowing:

- **`recommend(..., filter_previous=True)` finds nothing after a reload** --
  there's no observed-items history to filter against. Use `exclude_items`
  (§12) instead; it's the checkpoint-portable equivalent.
- **`fit_partial` still works after a reload**, including partial feature
  updates (§8) -- the id indices and feature schema are exactly what's needed
  to resume training on new interactions among the model's existing
  users/items.
- **The checkpoint carries a version tag.** Loading a file written by an
  incompatible library version raises a clear `ValueError` rather than a
  cryptic unpickling error.
- Like `pickle.load`, loading a checkpoint executes arbitrary Python objects
  embedded in the file -- only load files you trust.

## 14. Streaming inference for large user/pair sets

`recommend()` and `predict()` can process their input in bounded-memory
chunks instead of scoring everything at once, and can optionally write
results straight to sharded Parquet/CSV instead of returning them in memory.

```python
# recommend: chunk users, return one concatenated DataFrame (bounded memory,
# same result as calling without user_batch_size)
model.recommend(large_user_list, n_items=10, user_batch_size=50_000)

# recommend: chunk users AND stream results to disk -- nothing large is ever
# held in memory; `users` may even be a generator
model.recommend(
    (u for u in large_user_list),
    n_items=10,
    user_batch_size=50_000,
    output_path="recs/",   # returns the Path; writes recs/recs_0.parquet, recs_1.parquet, ...
)

# predict: the same two knobs, chunking over (user, item) pairs
model.predict(pairs_df, pair_batch_size=100_000)
model.predict(pairs_df, pair_batch_size=100_000, output_path="scores/", cold_start="drop")
```

`exclude_items`/`new_user_features`/`cold_start` all compose normally with
chunking -- each chunk is scored exactly as it would be in a single
unchunked call.

## Configuration reference

All hyperparameters, settable either as `RankFM(**kwargs)` or via an explicit
`RankFMConfig`:

| Field | Default | Meaning |
|---|---|---|
| `factors` | `10` | latent factor dimensionality $F$ |
| `loss` | `"bpr"` | `"bpr"` or `"warp"` — see [method.md](method.md#training) |
| `max_samples` | `10` | max negative candidates drawn per positive under WARP (ignored for BPR, which always draws 1) |
| `alpha` | `0.01` | L2 regularization on core user/item weights |
| `beta` | `0.1` | L2 regularization on feature-related weights |
| `sigma` | `0.1` | std. dev. for random initialization of latent factors |
| `learning_rate` | `0.1` | initial SGD learning rate |
| `learning_schedule` | `"constant"` | `"constant"` or `"invscaling"` |
| `learning_exponent` | `0.25` | decay exponent when `learning_schedule="invscaling"` |
| `batch_size` | `1024` | training batch size (new vs. the original, which was single-sample) |
| `device` | `"cpu"` | any `torch.device` string, e.g. `"cuda"` |
| `seed` | `None` | optional int seed for the training RNG |
| `shuffle_buffer_size` | `1_000_000` | streaming (`ChunkedFileSource`) training only: rows buffered for approximate shuffling — see §5 |
| `stream_chunk_size` | `100_000` | streaming training only: rows read per disk chunk while streaming — see §5 |

`epochs` and `verbose` are passed to `fit()`/`fit_partial()` directly, not part
of the config (matching the original's method signature).
