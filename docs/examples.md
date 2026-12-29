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

## 1. Quickstart: fit, score, recommend

```python
from rankfm_torch import RankFM, items_by_user

model = RankFM(factors=16, loss="warp", max_samples=10)
model.fit(interactions, epochs=10, verbose=True)

# one row per user, with that user's items as a list
history = items_by_user(interactions)
print(history.head(3))

# score: rank a given list of items for each user
ranked = model.score(history.head(2))
print(ranked.head())

# recommend: top-5 items per user...
recs = model.recommend(list(range(5)), n_items=5)

# ...or top-5 leaving out what each user already has
recs = model.recommend(history.head(5), n_items=5, cold_start="drop")
print(recs)
```

```text
   user_id                                  items
0        0    [10, 1, 8, 4, 5, 22, 21, 19, 0, 16]
1        1   [0, 1, 6, 20, 15, 10, 11, 23, 24, 2]
2        2  [7, 2, 16, 19, 11, 15, 12, 23, 9, 18]

   user_id  item_id     score  rank
0        0        1  0.724644     1
1        0       22  0.638343     2
2        0        8  0.418420     3
3        0       21  0.401139     4
4        0        5  0.361204     5
```

(No seed is set, so the scores vary from run to run.)

The two inference functions take the same input, however the model was
trained (in memory, from files, or reloaded from a checkpoint): a table whose
**first column is the user id** and whose **second column is a list of item
ids**. For `score` the list is what to rank. For `recommend` it is what to
leave out of the top k, and it is optional. See §12 for the details.

`interactions` can be a `pandas.DataFrame` (any two columns, in `[user_id,
item_id]` order) or a `numpy.ndarray`. User/item ids can be arbitrary integers
or strings — they don't need to be pre-mapped to a contiguous range.

`RankFM(...)` accepts either keyword hyperparameters directly (as above) or an
explicit `RankFMConfig`:

```python
from rankfm_torch import RankFM, RankFMConfig

config = RankFMConfig(factors=16, loss="warp", max_samples=10, optimizer="adagrad")
model = RankFM(config)
```

See [Configuration reference](#configuration-reference) below for every field.

> **Careful with `cold_start="drop"` and `n_items`.** If, after leaving out
> the items passed with a user, or simply because the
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

Every metric makes one `model.recommend` call and nothing else. To measure
with each user's training items left out of the top k, pass them as `exclude`
(the user + item-list table from §12):

```python
from rankfm_torch import items_by_user

seen = items_by_user(train[["user_id", "item_id"]])
print("hit_rate, training items left out:", hit_rate(model, valid_pairs, k=5, exclude=seen))
```

`user_features` and `item_features` are also accepted and handed to
`recommend` unchanged (§11).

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
    sample_weight_col=None,              # optional per-row weight column, see §15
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
- **Inference is identical.** `score` and `recommend` never read training
  history, so a model fit from files takes the same inputs and gives the same
  kind of output as one fit in memory (§12).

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

## 11. Features at inference: new users, new items, changed values

The model stores the user and item feature values it was fit with and uses
them for every call. `score` and `recommend` also accept `user_features` and
`item_features` (the same format as in `fit`: first column the id, the rest
numeric) to change that for one call. The table does not have to be complete;
pass only the ids you care about.

| A row for... | What it does |
|---|---|
| a known user or item | Replaces the stored feature values for this call only. The model is not modified. |
| an unknown user | Lets that user be scored, from features alone. |
| an unknown item | Lets that item be scored, from features alone. In `recommend` it joins the candidates for the top k. |

An unknown user has no learned vector, so it is scored as if
$\mathbf{v}_u = \mathbf{0}$; an unknown item has no learned bias or vector, so
$w_i = 0$ and $\mathbf{v}_i = \mathbf{0}$. See
[`method.md`](method.md#scoring-a-brand-new-user) for the derivation of both.

```python
model = RankFM(factors=16, loss="warp", max_samples=10)
model.fit(interactions, user_features=user_features, item_features=item_features, epochs=10)

NEW_USER, NEW_ITEM = 99999, 77777  # neither appeared in `interactions`
new_user = pd.DataFrame({"user_id": [NEW_USER], "is_premium": [1], "tenure_days": [180]})
new_item = pd.DataFrame({"item_id": [NEW_ITEM], "price": [19.99], "category_electronics": [1]})

candidates = pd.DataFrame({"user_id": [NEW_USER], "items": [[0, 1, NEW_ITEM]]})

# without features: nothing to score the new user with
model.score(candidates)
#    user_id  item_id  score  rank
# 0    99999        0    NaN  <NA>
# 1    99999        1    NaN  <NA>
# 2    99999    77777    NaN  <NA>

# with features for both: every pair is scored
model.score(candidates, user_features=new_user, item_features=new_item)
#    user_id  item_id      score  rank      (no seed is set, so exact values vary per run)
# 0    99999        1   0.379981     1
# 1    99999    77777  -0.349030     2
# 2    99999        0  -0.558003     3

# recommend() takes known and new users together, and the new item is a candidate
model.recommend([0, NEW_USER], n_items=5, user_features=new_user, item_features=new_item)

# a known user's features can be replaced for one call, e.g. "what if user 0 were premium?"
what_if = pd.DataFrame({"user_id": [0], "is_premium": [1], "tenure_days": [900]})
model.recommend([0], n_items=5, user_features=what_if)
```

A few things worth knowing:

- **A row for a known id overrides, for that call only.** The stored values
  are untouched; `fit_partial(..., user_features=...)` (§8) is how to change
  them permanently.
- **An unknown id with no feature row is not scored**: `NaN` with
  `cold_start="nan"`, removed with `"drop"`.
- **The feature schema must match exactly.** The table needs the same feature
  columns, in the same order, the model was fit with; a different column count
  raises `ValueError`. Scale the values the same way as the training features.
- **The model must have been fit with that kind of feature.** Passing
  `user_features` to a model fit without user features raises `ValueError`
  (there are no learned weights to apply them to); the same goes for items.
- **New items start from features only.** With no interactions behind it, a
  new item's score says how well its features match each user, not how
  popular it is, so it can rank above or below where it will settle once the
  model is trained on it.
- `similar_items` / `similar_users` always use the stored values.

## 12. The input table: a user and a list of items

`score` and `recommend` read one format: a table whose first column is the
user id and whose second column holds a list of item ids. Columns are read by
position, so their names don't matter. `items_by_user` builds the table from
interaction rows:

```python
from rankfm_torch import items_by_user

history = items_by_user(train[["user_id", "item_id"]])
#    user_id                          items
# 0        0   [10, 1, 8, 4, 5, 22, 21, 19]
# 1        1  [0, 1, 6, 20, 15, 10, 11, 23]
```

**`recommend`: the list is what to leave out.** The model keeps no purchase
history for inference. To leave out what a user already has, pass it:

```python
model.recommend(history, n_items=10)                    # top 10, not counting each user's own items
model.recommend(history["user_id"], n_items=10)         # top 10, nothing left out
model.recommend([1, 2, 3], n_items=10)                  # a plain list of users works too

by_hand = pd.DataFrame(
    {
        "user_id": [1, 2, 3],
        "items": [
            [10, 11],   # user 1: leave these two out
            [],         # user 2: nothing left out
            None,       # user 3: nothing left out (None/NaN both mean "nothing")
        ],
    }
)
model.recommend(by_hand, n_items=10)
```

The list can hold anything you don't want returned, not only past purchases:
out-of-stock items, items already shown, a category to suppress. Item ids the
model doesn't know are ignored.

**`score`: the list is what to rank.** The result has one row per (user,
item), with the score and the item's rank within that user's list (1 = best):

```python
candidates = pd.DataFrame({"user_id": [1, 2], "items": [[3, 8, 15, 21], [3, 8]]})
model.score(candidates)
#    user_id  item_id     score  rank
# 0        1        3  3.887510     1
# 1        1       15  1.722018     2
# 2        1        8 -1.454053     3
# 3        1       21 -1.564853     4
# 4        2        3  1.935850     1
# 5        2        8 -0.735668     2
```

A (user, item) that can't be scored, because the user or the item is unknown
and has no feature row (§11), keeps its row with a `NaN` score and rank after
that user's ranked items. `cold_start="drop"` removes those rows instead.

Because the caller supplies the data, the same call gives the same result for
a model fit in memory, fit from files (§5), or reloaded from a checkpoint
(§13).

## 13. Saving and loading a fitted model

`RankFM.save`/`RankFM.load` persist a fitted model to a single file via
`torch.save`. The checkpoint is deliberately **slim**: it saves the learned
weights, the user/item id indices, the feature schema, and the optimizer's
state -- but *not* the per-interaction training rows or the observed-items
exclusion set, since those can be tens of millions of rows and aren't needed
for inference.

```python
model.fit(interactions, user_features=user_features, epochs=10)
model.save("model.pt")

reloaded = RankFM.load("model.pt")
reloaded.score(candidates)
reloaded.recommend(history, n_items=10)

# reloaded onto a different device:
reloaded_gpu = RankFM.load("model.pt", device="cuda")
```

Consequences of the slim checkpoint, worth knowing:

- **Inference is unaffected.** `score` and `recommend` take their item lists
  from the caller (§12), so a reloaded model returns exactly what the original
  did for the same input.
- **`fit_partial` still works after a reload**, including partial feature
  updates (§8) -- the id indices and feature schema are exactly what's needed
  to resume training on new interactions among the model's existing
  users/items. The optimizer's state is restored too, so a resumed
  Adagrad/Adam run keeps its accumulated per-parameter history (§16).
- **Optimizer state adds to the file size**: roughly the size of the weights
  again for Adagrad, twice that for Adam, nothing for SGD.
- **The checkpoint carries a version tag.** Loading a file written by an
  incompatible library version raises a clear `ValueError` rather than a
  cryptic unpickling error.
- Like `pickle.load`, loading a checkpoint executes arbitrary Python objects
  embedded in the file -- only load files you trust.

## 14. Inference in batches for large user sets

`recommend()` and `score()` can process their input in bounded-memory
batches instead of all at once, and can optionally write results straight to
sharded Parquet/CSV instead of returning them in memory.

```python
# recommend: batch the users, return one DataFrame (bounded memory, same
# result as calling without user_batch_size)
model.recommend(history, n_items=10, user_batch_size=50_000)

# recommend: batch the users AND write results to disk
model.recommend(
    history,
    n_items=10,
    user_batch_size=50_000,
    output_path="recs/",   # returns the Path; writes recs/recs_0.parquet, recs_1.parquet, ...
)

# score: the same two knobs
model.score(candidates, user_batch_size=50_000)
model.score(candidates, user_batch_size=50_000, output_path="scores/", cold_start="drop")
```

`user_features`/`item_features`/`cold_start` all compose normally with
batching -- each batch is scored exactly as it would be in a single call.

## 15. Weighting interactions with `sample_weight`

Every training row can carry a weight. The weight multiplies that row's loss,
so it scales how hard that one update pushes (see
[method.md](method.md#sample-weights)). It is the way to say that some
interactions should count for more than others: bought more often, bought
more recently, and so on.

**How to weight is your decision as the person preparing the data.** The
library applies whatever weights it is given and does not judge them. It also
does not validate them: a zero weight silently switches that row's ranking
loss off, a negative weight silently trains the model to rank that item
*lower*, and a `NaN` weight only surfaces as a `FloatingPointError` about
non-finite model weights at the end of the epoch. Check weights before
fitting (a helper is at the end of this section).

### Passing weights

For an in-memory fit, the weight is a separate array aligned row-for-row with
the interactions. For a streaming fit it is a column in the file, named by
`sample_weight_col`:

```python
from rankfm_torch import ChunkedFileSource, RankFM

# in memory: interactions stay two columns, weights ride alongside
model = RankFM(factors=8, loss="bpr", seed=0)
model.fit(pairs[["user_id", "item_id"]], sample_weight=pairs["weight"], epochs=5)

# streaming: the weight is a column of the file
pairs[["user_id", "item_id", "n_purchases", "weight"]].to_parquet("pairs.parquet", index=False)
source = ChunkedFileSource(
    path="pairs.parquet",
    format="parquet",
    user_col="user_id",
    item_col="item_id",
    sample_weight_col="weight",
)
model_streamed = RankFM(factors=8, loss="bpr", seed=0)
model_streamed.fit(source, epochs=5)
```

`pairs` is built in the next two snippets.

### Collapsing repeated interactions into one row per pair

Weights matter most when the same `(user, item)` pair occurs many times, as in
purchase or play logs. The quickstart dataset has each pair once, so the
examples here use a repeat-purchase version of it, in which each pair is
bought between 1 and 8 times on different days:

```python
rng = np.random.default_rng(1)
repeats = rng.geometric(0.45, size=len(interactions_with_ts)).clip(max=8)
purchases = interactions_with_ts.loc[interactions_with_ts.index.repeat(repeats)].reset_index(drop=True)
purchases["ts"] += pd.to_timedelta(rng.integers(0, 60, size=len(purchases)), unit="D")
# 541 purchase rows covering 247 distinct (user, item) pairs
```

Group to one row per pair, keeping the count:

```python
pairs = (
    purchases.groupby(["user_id", "item_id"], sort=False)
    .agg(n_purchases=("ts", "size"), last_ts=("ts", "max"))
    .reset_index()
)
n = pairs["n_purchases"]


def mean_one(w):
    """Rescale weights to average 1, so the learning rate keeps its usual meaning."""
    return (w / w.mean()).astype("float32")
```

Fewer rows means a smaller file, less data on the training device, and
proportionally fewer steps per epoch. What remains is choosing the weight.

### The options at a glance

| Option | Rewards | Pros | Cons | Use it when |
|---|---|---|---|---|
| A. Duplicated rows, no weight | frequency, in full | Best-behaved updates: every step is normal-sized and each repeat meets a fresh negative. No choices to make. | Largest data and slowest epochs. Heavy repeaters dominate each epoch. | The data fits comfortably and you want a baseline to judge the others against. |
| B. Raw count | frequency, in full | Simplest collapse. Same total emphasis per pair as A. | One step as large as the largest count; can destabilize training. One negative per pair per epoch. | Counts are small (single digits) and not skewed. |
| C. Log-dampened count | frequency, compressed | Bounded spread, keeps the ordering, needs only the count. | Understates very heavy repeaters. The amount of compression is a judgment call. | Default for repeat-interaction data with skewed counts. Used in the Instacart notebook. |
| D. Square root or cap | frequency, compressed | Square root is gentler than log; a cap gives a hard, easily explained ceiling. | Square root is still unbounded for very large counts; a cap treats everything above it alike. | You want less compression than log, or a ceiling you can state in one sentence. |
| E. Capped duplication with a mild weight | frequency, compressed | Keeps some of A's fresh negatives and normal-sized steps at a fraction of the rows. | Two knobs (cap and weight); more rows than a full collapse. | A full collapse loses quality but the full data is too big. |
| F. Purchase rate | habit strength | Bounded by construction. Comparable between light and heavy users. | Needs a count of each user's sessions or orders. Noisy for users with few of them. | Users differ widely in activity and you care about "buys it every time" over raw volume. |
| G. Recency decay | recent behavior | Matches next-interaction prediction, where recent habits matter most. Combines frequency and recency in one number. | Needs timestamps. The half-life is a tuning choice. Old-only pairs can get weights near zero. | Tastes drift, catalogs turn over, or the target is the user's next basket or session. |
| H. Per-user normalization | each user more equally | Stops a few very active users from dominating the loss. | Shrinks every individual interaction of an active user. Changes what the metrics favor. | Activity is very uneven and quality for light users matters. |
| I. Popularity down-weighting | less popular items | Counteracts the pull toward the same few bestsellers. | Usually lowers headline hit rate, since popular items are often the right answer. | Coverage or discovery matters more than top-K accuracy. |

A through E are different ways to treat *how often* a pair occurs; pick one.
F through I answer different questions and can be multiplied onto whichever of
A through E you chose (for example C times H).

### A. Duplicated rows, no weight

Leave the data as it is and pass no weight: `model.fit(purchases[["user_id",
"item_id"]])`. A pair bought ten times gets ten ordinary updates per epoch,
each against a newly sampled negative. Statistically this is the gentlest
form of weighting, and it is the reference the other options approximate
more cheaply.

### B. Raw count

```python
w_count = mean_one(n)
```

One row per pair, weighted by how many times it occurred. The total emphasis
on each pair matches option A, but it arrives as a single update that is
`count` times as large, against one negative. With a maximum count of 8 this
is tolerable. With counts in the tens or hundreds, the largest steps can
overshoot, and under WARP the weight also multiplies the rank multiplier.

### C. Log-dampened count (the Instacart notebook's choice)

```python
w_log = mean_one(1.0 + np.log(n))
```

A pair seen once gets `1` before rescaling, and each doubling of the count
adds a fixed amount. The ordering is kept and the spread stays small however
skewed the counts are. [`notebooks/instacart.ipynb`](../notebooks/instacart.ipynb)
uses exactly this: counts there run from 1 to 99, and the resulting weights
run from about 0.67 to about 3.7 with a mean of 1, where the raw count would
have made the largest step 99 times the smallest.

### D. Square root or cap

```python
w_sqrt = mean_one(np.sqrt(n))
w_cap = mean_one(np.minimum(n, 3))
```

The square root compresses less than the log, so heavy repeaters keep more of
their lead. The cap says "more than 3 purchases counts the same as 3", which
is easy to explain and gives a guaranteed ceiling.

### E. Capped duplication with a mild weight

```python
k = np.minimum(n, 3)
capped = pairs.loc[pairs.index.repeat(k)].reset_index(drop=True)
capped["weight"] = mean_one(
    np.sqrt(capped["n_purchases"] / np.minimum(capped["n_purchases"], 3))
)

model = RankFM(factors=8, loss="bpr", seed=0)
model.fit(capped[["user_id", "item_id"]], sample_weight=capped["weight"], epochs=5)
```

Each pair is kept as up to 3 rows, and whatever count is left over goes into
a dampened weight. Repeated pairs still get several normal-sized updates with
different negatives per epoch, without paying for every duplicate.

### F. Purchase rate

```python
purchases["day"] = purchases["ts"].dt.normalize()
days_with_item = purchases.groupby(["user_id", "item_id"], sort=False)["day"].nunique()
days_active = purchases.groupby("user_id")["day"].nunique()
rate = days_with_item / days_with_item.index.get_level_values("user_id").map(days_active)
w_rate = mean_one(rate.to_numpy())
```

The share of a user's active days (or orders, or sessions) on which they
bought the item. It lies between 0 and 1 before rescaling, so it cannot blow
up, and it separates "every visit" from "five times across eighty visits",
which a count cannot. For users with only a handful of visits the rate is
coarse; consider a floor on the denominator.

### G. Recency decay

```python
half_life_days = 30
age_days = (purchases["ts"].max() - purchases["ts"]).dt.days
purchases["decayed"] = 0.5 ** (age_days / half_life_days)
decayed = purchases.groupby(["user_id", "item_id"], sort=False)["decayed"].sum()

w_recency = mean_one(decayed.to_numpy())
w_recency_floor = mean_one(0.25 + decayed.to_numpy())
```

Each purchase counts for half as much for every `half_life_days` of age, and
the pair's weight is the sum, so recent and frequent both raise it. Choose the
half-life from how fast behavior changes in your domain, and measure age from
the end of the *training* window, never from data the model should not have
seen. On its own the decay can push old pairs toward zero, which amounts to
deleting them; the floor (`0.25 +`) keeps them in play. On this dataset the
plain version spans 0.13 to 5.19 and the floored one 0.36 to 4.12.

### H. Per-user normalization

```python
user_total = w_log.groupby(pairs["user_id"]).transform("sum")
w_user = mean_one(w_log / np.sqrt(user_total))
```

Dividing by the user's total weight would give every user exactly the same
say; dividing by its square root, as here, is a common halfway point that
reins in the heaviest users without flattening them.

### I. Popularity down-weighting

```python
item_pop = pairs.groupby("item_id")["user_id"].transform("nunique")
w_pop = mean_one(w_log / np.sqrt(item_pop))
```

Interactions with items that many users have are worth a little less each.
This trades some top-K accuracy for recommendations that reach further into
the catalog, so check both kinds of metric (§4's `diversity` alongside
`hit_rate`) before keeping it.

### Which to start with

- **Repeat-interaction data with skewed counts** (groceries, plays, visits):
  C. It is the least likely to surprise you and needs nothing but the count.
- **Predicting the next basket or session**: G, with a floor, once C is
  working as a baseline.
- **A few users account for most of the rows**: multiply your choice by H.
- **Recommendations feel like the same bestsellers for everyone**: try I, and
  expect hit rate to fall.
- **Each pair occurs once** (ratings converted to implicit, one-off
  purchases): there is nothing to collapse. Leave `sample_weight` out unless
  you have a separate signal such as recency or interaction strength.
- **You can afford the full data**: run A as well, at least once. It is the
  honest baseline for whether a collapsed, weighted version loses anything.

### Keeping updates healthy

- **Positive and finite, always.** Drop or floor anything that would be zero,
  negative or missing.
- **Keep the spread modest.** A largest-to-smallest ratio in the single digits
  is comfortable. Tens or more means some steps are far larger than the
  learning rate was chosen for.
- **Rescale to a mean of 1.** The data loss then stays on the same scale as an
  unweighted fit. Regularization (`alpha`, `beta`) is not scaled by the
  weight, so shrinking all weights also strengthens regularization relative
  to the data. Under `optimizer="sgd"` the overall scale of the weights also
  multiplies every step; Adagrad and Adam (see §16) largely normalize an
  overall scale away, but the *relative* spread between rows still matters.
- **Remember what collapsing removes.** One row per pair means one sampled
  negative per pair per epoch and fewer steps per epoch. If quality drops
  after collapsing, raise `epochs` before blaming the weight.
- **Be more conservative under WARP.** The weight multiplies WARP's own
  rank-based multiplier, so large weights compound.
- **Change one thing at a time and compare on a held-out set.** None of these
  is better in general; which wins depends on the data and on what the
  evaluation rewards.

A quick check to run on any weight before fitting:

```python
def check_weights(w):
    w = np.asarray(w, dtype="float64")
    assert np.isfinite(w).all(), "weights must be finite"
    assert (w > 0).all(), "weights must be positive"
    print(f"min={w.min():.2f}  mean={w.mean():.2f}  max={w.max():.2f}  max/min={w.max() / w.min():.1f}")

check_weights(w_log)
# min=0.63  mean=1.00  max=1.95  max/min=3.1
check_weights(w_count)
# min=0.46  mean=1.00  max=3.65  max/min=8.0
```

## 16. Choosing an optimizer

`optimizer` selects how gradients are turned into updates. The default is
Adagrad; nothing needs to be passed to get it:

```python
from rankfm_torch import RankFM, RankFMConfig

model = RankFM(factors=16, seed=0)                    # adagrad, learning_rate 0.05
model.fit(interactions, epochs=10)

RankFMConfig().effective_learning_rate                # 0.05
RankFMConfig(optimizer="sgd").effective_learning_rate   # 0.1
RankFMConfig(optimizer="adam").effective_learning_rate  # 0.001
```

`learning_rate=None` (the default) means "the default rate for this
optimizer". `effective_learning_rate` reports the rate that will be used. Set
`learning_rate` yourself to override it, and change it together with the
optimizer, since the three work on different scales:

```python
model_sgd = RankFM(factors=16, optimizer="sgd", learning_rate=0.1, batch_size=32, seed=0)
model_sgd.fit(interactions, epochs=10)

model_adam = RankFM(factors=16, optimizer="adam", learning_rate=0.001, seed=0)
model_adam.fit(interactions, epochs=10)
```

| `optimizer` | Use it when | Watch for |
|---|---|---|
| `"adagrad"` (default) | Almost always. Users and items that appear rarely still get useful updates at large batch sizes. | Steps shrink as history accumulates, so very long runs learn progressively less per epoch. |
| `"sgd"` | You want the original `rankfm` update rule, or a direct comparison with it. | Updates to user/item embeddings scale with `learning_rate / batch_size`. Keep `batch_size` small (tens, not thousands) or expect to need many more epochs. |
| `"adam"` | Adagrad's steps have decayed too far on a long run, or you are matching another Adam-trained model. | Momentum keeps moving a parameter after its last batch; retune `alpha`/`beta` rather than reusing SGD values. |

**How batch size and learning rate interact.** The batch loss is an average,
so each row's gradient is divided by `batch_size` (see
[method.md](method.md#optimizer)). Under SGD that division carries straight
through to any parameter used by only one row of the batch, which is the
usual case for a user's or an item's embedding: doubling the batch halves
those updates. Adagrad and Adam rescale each parameter's gradient by its own
history, so the division largely cancels and `batch_size` goes back to being a
speed and memory choice. With either of those, pick the largest batch that
fits and tune `learning_rate`.

**Reproducing earlier results.** Before this option existed, training was
always SGD at a learning rate of 0.1. `RankFM(optimizer="sgd")` is that
configuration. A checkpoint saved by the earlier version loads with
`optimizer="sgd"` recorded in its config.

**Incremental training.** The optimizer is created at the first `fit()` and
reused by every `fit_partial` after it, so Adagrad's and Adam's accumulated
history carries on across calls. `save()` writes that state into the
checkpoint and `load()` restores it, so training resumed from a file continues
exactly as it would have in the original session. `fit()` (as opposed to
`fit_partial`) discards both the weights and the optimizer history. The
learning-rate *schedule* is separate: `invscaling` counts epochs from zero
within each call.

**Check against a baseline.** Whichever optimizer you use, compare the fitted
model with a most-popular-items baseline on held-out data (§17). A personalized
model that only matches that baseline has learned item popularity and little
else, which usually means the embeddings are under-trained (more epochs, a
higher learning rate, or with SGD a smaller batch).

## 17. Most-popular baseline

The simplest recommender gives everyone the same list: the items the most
users interacted with. It needs no training, and it is the number a
personalized model has to beat. `most_popular_items` returns that list:

```python
from rankfm_torch import MostPopular, most_popular_items

most_popular_items(train[["user_id", "item_id"]], n_items=5)
# array([ 5,  6, 16,  1, 18])
```

`MostPopular` wraps the same ranking in a `recommend()` and a `score()` with
the inputs and outputs of `RankFM`'s, so it can be passed to every metric in
`rankfm_torch.evaluation` in place of a model:

```python
baseline = MostPopular().fit(train[["user_id", "item_id"]])
seen = items_by_user(train[["user_id", "item_id"]])

baseline.recommend([0, 1, 2], n_items=5)      # same list for everyone
baseline.recommend(seen.head(3), n_items=5)   # skipping what each user has
baseline.score(seen.head(3))                  # a given list ranked by popularity

print("baseline hit_rate:", hit_rate(baseline, valid_pairs, k=5))
print("model hit_rate:   ", hit_rate(model, valid_pairs, k=5))
print("baseline, seen items left out:", hit_rate(baseline, valid_pairs, k=5, exclude=seen))
print("model, seen items left out:   ", hit_rate(model, valid_pairs, k=5, exclude=seen))
```

Worth knowing:

- **Popularity is the number of distinct users per item**, so repeated rows
  for the same pair don't inflate it. Pass `sample_weight` to `fit` (or to
  `most_popular_items`) to rank by summed weight instead. Ties go to the
  smaller item id, so the ranking is deterministic.
- **Leaving items out works as it does on `RankFM`**: pass them with the
  user, and the list moves further down the ranking to replace them. If fewer than
  `n_items` remain, `cold_start="nan"` pads the row and `"drop"` removes it.
- **No user is cold.** A user id never seen in `fit` gets the popular list
  like anyone else, where `RankFM` would return `NaN` or drop the row. Keep
  that in mind when the test set contains new users: the baseline is then
  being scored on users the model was not.
- **Compare like with like.** Evaluate the baseline and the model on the same
  users, the same `k`, and the same filtering. On data where people re-buy
  the same things (groceries), an unfiltered baseline is hard to beat because
  the most popular items are in most baskets; the filtered comparison says
  more about discovery.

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
| `optimizer` | `"adagrad"` | `"adagrad"`, `"sgd"` or `"adam"` — see §16 |
| `learning_rate` | `None` | initial learning rate; `None` uses the optimizer's default (`0.05` adagrad, `0.1` sgd, `0.001` adam) |
| `learning_schedule` | `"constant"` | `"constant"` or `"invscaling"` |
| `learning_exponent` | `0.25` | decay exponent when `learning_schedule="invscaling"` |
| `batch_size` | `1024` | rows per update step (new vs. the original, which was single-sample). Mostly a speed/memory setting under adagrad/adam; under sgd a larger batch also means smaller updates to user/item embeddings — see §16 |
| `device` | `"cpu"` | any `torch.device` string, e.g. `"cuda"` |
| `seed` | `None` | optional int seed for the training RNG |
| `shuffle_buffer_size` | `1_000_000` | streaming (`ChunkedFileSource`) training only: rows buffered for approximate shuffling — see §5 |
| `stream_chunk_size` | `100_000` | streaming training only: rows read per disk chunk while streaming — see §5 |

`epochs` and `verbose` are passed to `fit()`/`fit_partial()` directly, not part
of the config (matching the original's method signature).
