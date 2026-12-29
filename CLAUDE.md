# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
uv sync --extra dev                 # install/sync the environment (torch, numpy, pandas, pyarrow + dev tools)
uv run pytest                       # run the full test suite
uv run pytest tests/test_scoring_parity.py                       # a single test file
uv run pytest tests/test_scoring_parity.py::test_scoring_parity_both_features  # a single test
uv run pytest -k warp                # tests matching a keyword
uv run mypy src                      # strict type check (src only, not tests)
uv run ruff check .                  # lint (add --fix to auto-fix)
```

Dev dependencies live in `[project.optional-dependencies].dev` in
`pyproject.toml`. Don't use `uv add --dev`, it creates a separate
`[dependency-groups]` table instead of adding to that list — add new dev deps
to the existing list by hand and re-run `uv sync --extra dev`.

`mypy`'s `python_version` is pinned to `3.12` (the interpreter actually used
here) even though `requires-python` in `pyproject.toml` is `>=3.10` — a lower
`python_version` breaks parsing of installed numpy's own type stubs. Don't
"fix" this back to 3.10.

## What this repository is

A from-scratch PyTorch reimplementation of
[rankfm](https://github.com/etlundquist/rankfm) (Factorization Machines for
implicit-feedback ranking, trained with BPR/WARP loss). The original library
lives as a sibling directory (`../rankfm`, outside this repo) purely as a
read-only reference for understanding the algorithm and for parity tests —
never copy its code into this repo and never modify it. This is enforced by
`.githooks/pre-commit` (rejects copied/vendored original files, Cython
sources, and submodules/symlinks into `../rankfm`); enable it once per clone
with `git config core.hooksPath .githooks`. Its Cython extension
generally cannot be compiled in dev environments (needs gcc + Cython), which
is why the test strategy below exists.

Read `docs/method.md` before touching `model.py`/`losses.py`/`sampling.py` — it
explains the FM scoring equation term-by-term and the exact BPR/WARP training
mechanics this code implements, including the derivation for why certain terms
(user bias, user-feature linear term) are provably omittable rather than an
oversight.

## Architecture

**Data flow, in order:**

1. Raw interactions (`DataFrame`/`ndarray`, or a `ChunkedFileSource` for
   on-disk parquet/csv, single file or sharded directory) implement the
   `InteractionsSource` protocol (`data/protocol.py`; backends in
   `data/in_memory.py` and `data/streaming.py`).
2. `Dataset.build()` (`dataset.py`) makes two passes over `iter_chunks()`:
   pass 1 builds `IdIndex` (sorted-unique id↔index mapping, `indexing.py`);
   pass 2 maps rows through that index (dropping unmapped ids) and builds
   `ObservedItems` (`observed.py`) — a single sorted array of
   `user_idx * num_items + item_idx` keys used for vectorized negative-sample
   exclusion via `torch.searchsorted`, replacing the original's
   per-user-dict-of-arrays structure.
3. `RankFMModule` (`model.py`), an `nn.Module` holding `w_i`, `v_u`, `v_i`,
   `w_if`, `v_uf`, `v_if` as parameters and `x_uf`/`x_if` as buffers.
   `score_batch`/`all_item_scores` compute the FM equation; **every term has
   an inline comment citing the exact line range in the original's
   `_rankfm.pyx` it reproduces — preserve these when editing, they're the
   correctness cross-reference reviewers use.**
4. Training: `sampling.py::sample_negatives` (vectorized rejection sampling)
   → `losses.py::resolve_warp_candidates` (batched reproduction of the
   original's sequential WARP margin-search loop — BPR is literally the
   `num_candidates=1` case of this same function, not a separate code path)
   → `losses.py::pairwise_batch_loss` → `training.py::Trainer.run`. The
   optimizer comes from `training.py::build_optimizer` (shared with the
   streaming trainer) per `config.optimizer`: `"adagrad"` (default),
   `"sgd"` (plain `torch.optim.SGD(momentum=0)`, the original's manual
   no-momentum gradient descent) or `"adam"`. `config.learning_rate=None`
   resolves per optimizer via `config.effective_learning_rate`
   (`DEFAULT_LEARNING_RATES` in `config.py`) — read that property, never
   `learning_rate` directly. Adagrad is the default because mean reduction
   scales a one-row-per-batch embedding's SGD update by `learning_rate /
   batch_size`; see `docs/method.md`'s "Optimizer" section. Regularization
   always enters through the loss, never an optimizer's `weight_decay`.
   `RankFM` owns the optimizer (`self.optimizer`): built in
   `_init_first_fit`, passed into `Trainer`/`StreamingTrainer` on every
   `fit_partial` so Adagrad/Adam state carries across calls, reset by
   `fit()`, and saved/restored as `optimizer_state` in the checkpoint
   (read with `.get`, so files without it still load). `load()` stamps
   `optimizer="sgd"` onto configs pickled before the option existed.
   `pairwise_batch_loss` divides by
   `batch_size` (mean, not sum, reduction) — **load-bearing, not
   stylistic**: sum reduction scales the effective step size with
   `batch_size` while `learning_rate` stays at the original's per-sample
   default, which reliably diverges within a few epochs at realistic batch
   sizes once feature-factor terms are involved. Don't remove the `/
   batch_size` without re-reading `docs/method.md`'s "How this implementation
   trains" section.
5. `rankfm.py::RankFM` is the public estimator: the original's
   `fit`/`fit_partial`/`similar_items`/`similar_users` signatures, inference
   through `score` (rank a given list per user) and `recommend` (top k), plus
   new `save`/`load` (see below). There is deliberately no `predict`,
   `filter_previous` or `exclude_items`: see "Inference" below.
   `baselines.py::MostPopular` (and the `most_popular_items` shortcut) is a
   non-personalized reference with the same `recommend()` layout, usable
   with every metric in `evaluation.py`; it is independent of the model code.
6. `streaming_training.py::StreamingBatchLoader`/`StreamingTrainer` is the
   out-of-core alternative to `training.py::Trainer`, used automatically when
   `fit`/`fit_partial` is passed a `ChunkedFileSource` (routed in
   `rankfm.py::RankFM._fit_partial_streaming`). It shares `training.py`'s
   `train_step`/`assert_params_finite`/`learning_rate_for_epoch` helpers (same
   loss/optimizer math) but never materializes interaction rows: it streams
   chunks off disk into a bounded shuffle buffer and uses **per-batch**
   negative-sample exclusion (only the current batch's positives) instead of
   the global `ObservedItems` set, so training memory is O(batch +
   shuffle_buffer) rather than O(distinct interactions). This is an accepted
   tradeoff (occasional false-negative sampling across batch boundaries), not
   a bug — see `docs/examples.md` §5.

**Preserved quirk (do not "fix" without being asked):** `fit_partial` on an
already-fit model does not accept new user/item ids. `IdIndex` is only ever
built on the first `fit()`; a later `fit_partial()` maps new rows through the
*existing* index via `Dataset.with_new_batch` (replacing the training rows,
unioning the observed-items set, matching `Dataset.extend`'s original
semantics) — unknown ids are dropped. Unlike the original, dropped ids are now
**reported to the console by id** (`RankFM._report_dropped_ids`) rather than
silently discarded; the *dropping* behavior itself is preserved, only its
visibility changed.

**Feature tables across `fit_partial` calls are stateful, not
resupply-required:** omitting `user_features`/`item_features` on a
`fit_partial` call leaves the existing `x_uf`/`x_if` buffer untouched (they
used to require full resupply every call — this was relaxed). A supplied
table may cover just a subset of known ids (`features.py::update_feature_rows`
merges those rows into the existing buffer, leaving the rest alone). The
feature-factor weight matrix's column count and "was any feature supplied at
first fit" status are still fixed forever at the first `fit()`
(`RankFM._apply_partial_feature_update` enforces this).

**`save`/`load` produce a deliberately slim checkpoint** (`_CHECKPOINT_VERSION`
in `rankfm.py`): weights via `model.state_dict()`, the two `IdIndex` objects,
the feature schema, and the optimizer's `state_dict()` — **not** the per-interaction rows or the
`ObservedItems` exclusion set (potentially tens of millions of entries, and
unnecessary for inference). `load()` rebuilds an index-only `Dataset` via
`Dataset.index_only`.

**Inference never reads training history.** A fitted model is the same
PyTorch module however it was trained, so `score` and `recommend` take
everything from the caller, in one format (`inputs.py`): a table whose first
column is the user id and whose second column is a list of item ids —
the items to rank (`score`) or to leave out of the top k (`recommend`, where
the list is optional). `items_by_user` builds that table from interaction
rows. `ObservedItems` exists only for negative sampling during training. Do
not reintroduce a model-held history filter (the old `filter_previous`): it
worked after an in-memory fit and silently did nothing after a streaming fit
or `load()`. The evaluation metrics follow the same rule: each makes one
`recommend` call and takes an optional `exclude` table.

**Inference scoring goes through one regrouped form of the equation**
(`RankFMModule.user_terms` / `item_terms` / `pair_scores` / `matrix_scores`
in `model.py`; training still uses `score_batch`). `RankFM._inference` builds
the per-call item terms once, `_user_terms` the per-batch user terms.
`score`/`recommend` accept `user_features` / `item_features`: a row for a
known id overrides the stored buffer for that call only, a row for an unknown
id scores it from features alone (zero `v_u`; zero `w_i` and `v_i`), and new
items are appended to a per-call `IdIndex` so `recommend` can return them.

**`recommend`/`score` support batched, optionally disk-written output**
(`user_batch_size` + `output_path` params): the input is processed in
bounded-memory batches and either concatenated or written as sharded
Parquet/CSV via `splitting.py::_write_shard`, returning the output `Path`
instead of a DataFrame.

`RankFMConfig` (`config.py`) is a frozen dataclass; `RankFM(**kwargs)` builds
one implicitly, or pass a `RankFMConfig` instance directly.

`evaluation.py` holds pure functions (`hit_rate`, `precision`, `recall`, etc.)
operating on anything exposing `.is_fit`/`.recommend()`/`.item_id` — ported
from the original's `evaluation.py`.

`splitting.py` is new (the original has no splitting utilities at all):
`split_by_time`/`split_leave_last_n` for in-memory `DataFrame`s, and
`split_by_time_streaming`/`split_leave_last_n_streaming` for disk-to-disk,
shard-by-shard splitting without full materialization in memory.

**Cold-start scoring for brand-new users and items** (`score`/`recommend`'s
`user_features` / `item_features` params) is also new — the original has no
equivalent at all. A user id absent from `IdIndex` has no learned `v_u`; treating it as
`v_u = 0` and substituting into the score equation makes the two terms that
depend on `v_u` vanish, leaving a well-defined score from the item bias,
item-feature linear term, and user-feature×item-factor interaction alone
(`RankFMModule.user_terms` with `known=False` in `model.py`,
`ad_hoc_feature_table` in `features.py` for the call-time feature-table
parsing). A brand-new item is the mirror image, with `w_i = 0` and `v_i = 0`
(`RankFMModule.item_terms`). See `docs/method.md`'s "Scoring a brand-new user" section for the
derivation and `tests/test_cold_start_users.py` for the exact-substitution
check; `tests/test_inference_features.py` checks the item side and the
call-time overrides.

## Testing philosophy

Since the original's Cython extension can't be compiled here, parity is
established differently per module:

- `test_scoring_parity.py` / `test_sampling_bpr_warp.py`: compare against
  hand-transcribed pure NumPy/Python reference implementations of the
  original's Cython math, transcribed directly from `_rankfm.pyx` (cited by
  line number). This is exact, not tolerance-based-in-spirit.
- `test_evaluation_parity.py`: imports the original's `rankfm.evaluation`/
  `rankfm.utils` directly via `sys.path` injection pointing at `../rankfm`.
  This works without compiling anything because those two modules are pure
  Python with zero dependency on the compiled `_rankfm` extension (confirmed:
  `rankfm/rankfm/__init__.py` is empty, so importing `rankfm.evaluation`
  never transitively imports `rankfm.rankfm`, which is the module that needs
  the extension).
- Full end-to-end training (`test_training_smoke.py`) is checked
  behaviorally/as a smoke test only — batched Torch SGD with Torch's RNG
  cannot bit-exactly replicate the original's sequential single-sample SGD
  with its own Mersenne Twister stream. This is an accepted, documented scope
  boundary, not a gap to close.

When adding a test that needs to validate against the original conceptually,
prefer the transcription-in-test approach over trying to make the original
importable/buildable.

## Documentation map

- `docs/method.md` — the model equation and BPR/WARP training mechanics,
  including what's exact vs. approximate relative to the original, and the
  cold-start-scoring derivation ("Scoring a brand-new user").
- `docs/examples.md` — runnable examples for every workflow (features,
  splitting, streaming/sharded data, out-of-core streaming training,
  evaluation, `fit_partial` incl. partial feature updates, cold-start scoring,
  GPU, `save`/`load`, the user + item-list input table, batched/disk-written
  `recommend`/`score`); every snippet was actually executed while writing
  the page, not hand-typed. Documents real gotchas: `cold_start="drop"`
  combined with `n_items` larger than what's available (e.g. after
  leaving out a user's history) silently drops whole user rows, and the split
  functions return full original rows (select `[user_id, item_id]` before
  calling `fit()`). §11 covers features at inference, §12 the input table. §17 covers the most-popular baseline. §16 covers choosing an `optimizer` and how batch
  size and learning rate interact. §15 covers choosing a `sample_weight` (raw count,
  dampened count, purchase rate, recency decay, per-user and popularity
  adjustments) with pros, cons and when to use each; weights are the data
  preparer's choice and are applied unvalidated (zero and negative weights
  are accepted silently).
- `README.md` — install/quickstart and links to the above.
- `notebooks/instacart.ipynb` — worked example on the Instacart data (read
  from the git-ignored `.data/`): collapses purchases to one row per
  (user, product) with a log-dampened, mean-1 weight, fits in-memory and
  streaming models, evaluates with and without filtering previous purchases,
  then saves and reloads both.

## Commit conventions

Do not add "Co-Authored-By: Claude" or any other AI-attribution trailer to
commit messages in this repository.
