# Method: Factorization Machines for Implicit-Feedback Ranking

This page describes the model `rankfm_torch.rankfm.RankFM` fits, and how training
works. It assumes you have interaction data of the form `(user, item)` — clicks,
purchases, watches, add-to-carts — with no explicit rating. This is *implicit
feedback*: you only ever observe positive signal, never an explicit "user
dislikes item" label.

The approach follows Rendle's
[Factorization Machines](https://www.csie.ntu.edu.tw/~b97053/paper/Rendle2010FM.pdf)
model class, adapted for ranking with
[Bayesian Personalized Ranking (BPR)](https://arxiv.org/pdf/1205.2618.pdf) and
[WARP](http://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.587.3946&rep=rep1&type=pdf)
loss — the same approach as the original
[rankfm](https://github.com/etlundquist/rankfm) library and its
[accompanying article](https://medium.com/data-science/factorization-machines-for-item-recommendation-with-implicit-feedback-data-5655a7c749db).
This package reimplements that method in batched PyTorch rather than
single-sample Cython; see [Training](#training) for what that changes.

## The model

Every user and item gets a learned latent vector (an embedding) in an
$F$-dimensional factor space. Optionally, users and items can also carry side
features (age/device/category/price/etc.) — the model learns how those
features interact with the *other* side's latent factors.

For a user $u$ and item $i$, the predicted utility (a real-valued score, higher
is better — not a probability or a rating) is:

$$
\hat{y}(u, i) \;=\; w_i \;+\; \mathbf{v}_u \cdot \mathbf{v}_i
\;+\; \sum_p x^{U}_{u,p} \, (\mathbf{v}^{U}_p \cdot \mathbf{v}_i)
\;+\; \sum_q x^{I}_{i,q} \, w^{I}_q
\;+\; \sum_q x^{I}_{i,q} \, (\mathbf{v}^{I}_q \cdot \mathbf{v}_u)
$$

Term by term:

| Term | Meaning |
|---|---|
| $w_i$ | item popularity bias — how generally desirable item $i$ is, regardless of user |
| $\mathbf{v}_u \cdot \mathbf{v}_i$ | the core collaborative-filtering signal: affinity between the user's and item's latent factors |
| $\sum_p x^{U}_{u,p}(\mathbf{v}^{U}_p \cdot \mathbf{v}_i)$ | how the user's features (if supplied) interact with the item's latent factors |
| $\sum_q x^{I}_{i,q}\, w^{I}_q$ | a linear effect of the item's own features (e.g. "items in category X score higher on average") |
| $\sum_q x^{I}_{i,q}(\mathbf{v}^{I}_q \cdot \mathbf{v}_u)$ | how the item's features interact with the user's latent factors |

`RankFMModule.score_batch` (in [`model.py`](../src/rankfm_torch/model.py))
computes exactly this, with each term commented against the line range in the
original's Cython source it reproduces.

### Relationship to the generic FM equation

Rendle's generic second-order FM, applied to a single feature vector
$\mathbf{x}$, scores it as:

$$
\hat{y}(\mathbf{x}) = w_0 + \sum_{k} w_k x_k + \sum_{k < l} \langle \mathbf{v}_k, \mathbf{v}_l \rangle\, x_k x_l
$$

a global bias, a linear term for *every* feature, and a pairwise interaction
term for *every pair* of features. If you built $\mathbf{x}$ by concatenating
`[user_id | item_id | user_features | item_features]` and applied this
literally, you'd get:

| Category | Terms |
|---|---|
| bias | $w_0$ |
| linear | $w_u$ (user bias), $w_i$ (item bias), $\sum_p x^U_{u,p} w^U_p$ (user-feature linear), $\sum_q x^I_{i,q} w^I_q$ (item-feature linear) |
| pairwise, routed through id embeddings | user-id$\times$item-id, user-id$\times$user-features, user-id$\times$item-features, item-id$\times$user-features, item-id$\times$item-features |
| pairwise, within one side | $\sum_{p<p'} x^U_{u,p} x^U_{u,p'} \langle \mathbf{v}^U_p, \mathbf{v}^U_{p'}\rangle$ (user-feature$\times$user-feature), $\sum_{q<q'} x^I_{i,q} x^I_{i,q'} \langle \mathbf{v}^I_q, \mathbf{v}^I_{q'}\rangle$ (item-feature$\times$item-feature) |
| pairwise, direct cross-side feature crossing | $\sum_{p,q} x^U_{u,p} x^I_{i,q} \langle \mathbf{v}^U_p, \mathbf{v}^I_q\rangle$ (user-feature$\times$item-feature, *not* routed through either id embedding) |

`RankFM` keeps exactly five of these: $w_i$, the item-feature linear term, the
user-id$\times$item-id interaction, the user-id$\times$item-features
interaction, and the item-id$\times$user-features interaction (the equation
above). Everything else is dropped — for two different reasons, and it's
worth being precise about which reason applies to which term.

#### Dropped because they provably cancel: everything that is a function of $u$ alone

Training never looks at a raw score in isolation — BPR/WARP both train on the
difference between two scores *for the same user* $u$ (see
[Training](#training)):

$$
\hat{y}(u,i) - \hat{y}(u,j)
$$

Write that difference out with every generic-FM term included:

$$
\hat{y}(u,i) - \hat{y}(u,j) =
\underbrace{(w_0 - w_0)}_{=\,0} +
\underbrace{(w_u - w_u)}_{=\,0} +
(w_i - w_j) +
\underbrace{\left(\sum_p x^U_{u,p} w^U_p - \sum_p x^U_{u,p} w^U_p\right)}_{=\,0} +
\left(\sum_q x^I_{i,q} w^I_q - \sum_q x^I_{j,q} w^I_q\right) +
\underbrace{\left(\sum_{p<p'} x^U_{u,p} x^U_{u,p'} \langle \mathbf{v}^U_p, \mathbf{v}^U_{p'}\rangle - \sum_{p<p'} x^U_{u,p} x^U_{u,p'} \langle \mathbf{v}^U_p, \mathbf{v}^U_{p'}\rangle\right)}_{=\,0} + \cdots
$$

Any term that depends **only on $u$** — not on which item is being
scored — is identical on both sides of the subtraction and cancels to exactly
zero, regardless of what value it takes. That covers $w_0$, $w_u$, the
user-feature linear term, the user-id$\times$user-features interaction (it's
just $\sum_p x^U_{u,p}\langle \mathbf{v}_u, \mathbf{v}^U_p\rangle$, a function
of $u$ only), **and the user-feature$\times$user-feature interaction** — it's
tempting to think of that last one as "different" since it involves two
feature values instead of one, but $x^U_{u,p}$, $x^U_{u,p'}$, and both
embeddings are all fixed for a given user regardless of which item is being
scored, so it's a function of $u$ alone exactly like the others and cancels
the same way. Such a term receives zero gradient during training and has zero
effect on the learned ranking for that user; computing it would be pure
wasted work, so the implementation simply never does. This is an algebraic
identity given the pairwise loss, not an approximation — and it's why the
equation looks asymmetric between users and items.

The terms that *do* survive are exactly the ones that depend on the
item — $w_i$, the item-feature linear term, and every interaction term that
involves $i$ or $j$ (not just $u$) — because those differ between the
positive and negative item and genuinely move the ranking.

#### Dropped by design, not by cancellation: item-side and cross-feature terms that *do* depend on the item

Three terms are **not** forced to zero by the argument above — they depend on
the item being scored (through $j$ vs. $i$, or through the item's own feature
values), so they could in principle carry useful signal, but the original
library never modeled them and this port preserves that scope:

- **item-id$\times$item-features** — $\sum_q x^I_{i,q}\langle \mathbf{v}_i, \mathbf{v}^I_q\rangle$: an item's own latent vector interacting with its own features. Differs between $i$ and $j$, so it wouldn't cancel.
- **item-feature$\times$item-feature** — interactions between different item feature dimensions on the *same* item (the item-side analog of the user-feature$\times$user-feature term above — but this one depends on $i$, so unlike its user-side counterpart it does *not* cancel).
- **user-feature$\times$item-feature, direct crossing** — a hypothetical term crossing a specific user feature with a specific item feature *without* routing through either id embedding (distinct from the two feature-interaction terms the model already has, both of which go through $\mathbf{v}_u$ or $\mathbf{v}_i$).

These are omitted presumably for parsimony (fewer weights to fit, faster
training), not because the math forces it. If you need them, the natural
place to add them is `RankFMModule.score_batch` in
[`model.py`](../src/rankfm_torch/model.py).

### What the model does *not* need

* No negative examples in your data — implicit feedback is positive-only, and
  negative examples are drawn synthetically during training (see below).
* No explicit ratings — the score is a relative ranking signal, not a
  prediction of a 1-5 star rating. Don't compare its absolute magnitude across
  different trained models; only relative order within one model matters.
* Side features are entirely optional per side. You can supply user features
  only, item features only, both, or neither.

## Training

Because there's no negative feedback in the data, the model can't be trained
with ordinary supervised regression/classification loss. Instead, training is
*pairwise*: for every observed `(user, item)` interaction, one or more
**unobserved** items are sampled as synthetic negatives, and the model is
pushed to score the observed item higher than the sampled negative(s) for that
user.

```
for each observed (u, i):
    sample j (an item u has never interacted with)
    push score(u, i) to be higher than score(u, j)
```

Two loss variants control *how* the negative is chosen and *how strongly* each
comparison is weighted:

### BPR (Bayesian Personalized Ranking)

Draw exactly one random negative $j$ per positive. The loss is the log-sigmoid
of the pairwise score difference:

$$
\mathcal{L}_{\text{BPR}} = -\log \sigma\big(\hat{y}(u,i) - \hat{y}(u,j)\big)
$$

Fast (one negative sample per step) but less discriminating — a random
negative is often already an "easy" negative the model already ranks below
$i$, giving a small, unhelpful gradient.

### WARP (Weighted Approximate-Rank Pairwise)

Draw up to `max_samples` candidate negatives per positive, stopping as soon as
one is found that violates a margin (i.e. `score(u,i) - score(u,j) < 1.0`, a
negative the model doesn't yet clearly rank below the positive). Among the
candidates actually drawn, keep the one with the *smallest* pairwise
utility — the hardest negative found. The number of candidates it took to find
a margin-violating negative (`sampled`) also produces a rank-based weight:

$$
\text{multiplier} = \frac{\log\!\big((I-1) / \text{sampled}\big)}{\log I}
$$

where $I$ is the total number of items. Intuitively: if it took many attempts
to find a negative the model ranks too close to the positive, the model is
already doing a good job separating them, so this update matters less (small
multiplier); if the very first random draw already violates the margin, the
model is doing a poor job for this user and the update should count for more
(multiplier near 1). WARP typically yields better ranking quality than BPR at
the cost of more per-step computation (`max_samples` candidate scores instead
of 1).

### Sample weights

Each training row may carry a weight $s_{ui}$ (`sample_weight`, default 1).
It multiplies that row's data loss, under either loss variant:

$$
\mathcal{L}_{ui} = s_{ui} \cdot \text{multiplier} \cdot
\Big(-\log \sigma\big(\hat{y}(u,i) - \hat{y}(u,j)\big)\Big)
$$

where the multiplier is WARP's rank-based factor above. BPR goes through the
same code with one candidate, so its multiplier is the constant
$\log(I-1)/\log I$, which is 1 for practical purposes. Because the gradient
scales with
$s_{ui}$, a weight acts as a per-row step-size multiplier: a row with weight
10 moves the parameters ten times as far as a row with weight 1, in a single
update against a single sampled negative. That differs from repeating the row
ten times, which gives ten ordinary updates against ten different negatives.
The regularization penalty below is not multiplied by the weight. Weights are
used as given, with no normalization or validation; see
[examples.md §15](examples.md#15-weighting-interactions-with-sample_weight)
for how to choose them.

### Regularization

L2 penalties keep weights from growing unbounded: `alpha` penalizes the core
user/item weights ($w_i$, $\mathbf{v}_u$, $\mathbf{v}_i$), `beta` penalizes
feature-related weights ($w^I$, $\mathbf{v}^U$, $\mathbf{v}^I$). Only rows
actually touched by a given training step are penalized — a user/item/feature
that never appears in a batch never gets decayed by that batch.

### Optimizer

The gradient of the batch loss is applied by one of three optimizers, chosen
with the `optimizer` setting. The loss, negative sampling and regularization
are the same for all three; only how a gradient becomes a parameter update
differs.

| `optimizer` | Update | Default `learning_rate` |
|---|---|---|
| `"adagrad"` (default) | Each parameter's step is divided by the root of its own accumulated squared gradients. | `0.05` |
| `"sgd"` | Plain gradient descent, no momentum: $\theta \leftarrow \theta - \eta \, g$. This is the original `rankfm`'s update rule. | `0.1` |
| `"adam"` | Like Adagrad but with a decaying gradient history, plus momentum. | `0.001` |

Leaving `learning_rate` unset uses the default in the table. The scales are
not interchangeable: 0.1 is a normal SGD rate and a very aggressive Adam rate.

**Why Adagrad is the default.** The batch loss is a mean over the batch (see
[below](#how-this-implementation-trains-and-whats-different-from-the-original)),
so every row's gradient is divided by `batch_size`. For a parameter that many
rows share (a feature weight, a popular item) those shares add back up to a
well-averaged, full-sized gradient. But a user's embedding usually appears in
at most one row of a batch, so under plain SGD its update is that one row's
gradient times `learning_rate / batch_size`: about 0.0001 at a learning rate
of 0.1 and a batch of 1,024. Such parameters learn very slowly, and more
slowly the larger the batch. Adagrad divides each parameter's gradient by the
size of the gradients that parameter has seen, which cancels the
`1 / batch_size` factor: a rarely-updated embedding takes steps on the order
of `learning_rate` itself, while frequently-updated parameters settle down as
their history accumulates. A parameter with a zero gradient (not touched by
the batch) does not move.

**What to know about each.**

* `"sgd"` is the one to use to reproduce the original algorithm. To get
  comparable learning on user/item embeddings it needs a small `batch_size`
  (the original is effectively `batch_size=1`), which is slow in PyTorch.
* `"adam"` carries momentum, so a parameter keeps moving for a few steps after
  the last batch that touched it, without that batch's regularization being
  re-applied.
* For all three, the L2 penalty enters through the loss, not through the
  optimizer's own weight decay, so only parameters a batch touched are
  penalized. Under Adagrad and Adam the penalty's gradient is rescaled along
  with the data gradient, so a given `alpha`/`beta` does not have the same
  effect as under SGD; retune them if you switch optimizers.
* The optimizer is created at the first `fit()` and kept. Every later
  `fit_partial` continues with the same accumulated history, and `save`/`load`
  store and restore it, so a resumed run picks up where it stopped. Calling
  `fit()` again starts over with fresh weights and a fresh optimizer.

### Learning rate schedule

For any optimizer, the base rate is either held `constant` or decayed by
`invscaling`:

$$
\eta_{\text{epoch}} = \frac{\eta_0}{(\text{epoch}+1)^{p}}
$$

where $p$ is `learning_exponent`.

### Weight initialization

Item bias ($w_i$) and item-feature linear weights ($w^I$) start at zero. Core
latent factors ($\mathbf{v}_u$, $\mathbf{v}_i$) are drawn from
$\mathcal{N}(0, \sigma^2)$. Feature-factor weights ($\mathbf{v}^U$,
$\mathbf{v}^I$) are drawn from $\mathcal{N}(0, (\alpha/\beta \cdot \sigma)^2)$
**only if that side's features were actually supplied** — otherwise they're
held at exactly zero, so an unused feature block can never inject random noise
into the score.

## How this implementation trains, and what's different from the original

The original `rankfm` trains with genuinely single-sample SGD: one
`(user, item)` triple at a time, in a Python/Cython loop, using its own
Mersenne Twister random stream for negative sampling. This package instead
**batches** the same algorithm in PyTorch (and, by default, applies the
updates with Adagrad instead of plain SGD; pass `optimizer="sgd"` for the
original's update rule):

* Negative sampling draws a whole batch of candidates at once and uses
  vectorized rejection sampling (`torch.searchsorted` against a sorted array of
  observed `(user, item)` keys) instead of a per-sample retry loop.
* WARP's "keep drawing until you find a margin violation, then take the worst
  of what you drew" logic is reproduced *exactly* in batched form: all
  `max_samples` candidates are drawn up front, and the same "first
  margin-violating position" and "minimum utility among only the candidates
  that would have actually been drawn up to that point" are computed via
  masking — given the same candidate draws, this produces the identical
  `sampled` count and chosen negative as the original's sequential loop (see
  `rankfm_torch.losses.resolve_warp_candidates`, and
  `tests/test_sampling_bpr_warp.py` for a test that checks this against a
  literal transcription of the original's loop).
* Regularization decay, which the original applies per-sample as it goes, is
  applied once per batch here — mathematically the same penalty, just settled
  synchronously for the whole batch rather than sequentially interleaved with
  each individual sample's update.
* The batch loss uses **mean**, not sum, reduction (divides the summed data +
  regularization loss by `batch_size`) — this is a deliberate, load-bearing
  choice, not a stylistic one. The original's single-sample SGD applies the
  full `learning_rate` to one example at a time; naively summing a whole
  batch's loss instead scales the effective gradient step with `batch_size`
  while `learning_rate` stays at the original's per-sample default, which
  reliably diverges within a handful of epochs at any realistic batch size
  once feature-factor terms are involved (verified empirically — sum
  reduction blew up by batch size 32 on a small synthetic dataset with
  ordinary-looking user features, even after increasing `beta`). Mean
  reduction keeps the step on *shared* parameters consistent regardless of
  `batch_size`. It does not do the same for parameters that only one row of a
  batch uses, which is most user and item embeddings: under `optimizer="sgd"`
  their updates shrink in proportion to `batch_size`, so there `batch_size`
  is a training setting as well as a performance one. The default Adagrad
  optimizer removes that dependence (see [Optimizer](#optimizer)), which is
  what makes `batch_size` close to a pure performance/memory knob in
  practice.

Because of the difference in *batching* and *random number stream*, this
implementation's training is not bit-for-bit identical to the original's for a
given seed — that would require either giving up batching entirely (defeating
the point of a GPU-friendly rewrite) or replicating the original's exact
Mersenne Twister sequence (not meaningfully useful, since batched SGD makes
different but equally valid stochastic choices at every step regardless).
What *is* validated for exactness against the original (see `tests/`):

* the scoring equation itself, term by term, against a hand-transcribed NumPy
  reference of the original's Cython math
* the WARP candidate-selection logic, given identical candidate draws
* the evaluation metrics (`hit_rate`, `precision`, `recall`, etc.), which are
  pure functions of a recommendation list and have no randomness at all
* end-to-end training behavior (loss decreasing, recommendations excluding
  previously-seen items, cold-start handling) as a behavioral/smoke check

## Inference

* **`score(data)`** takes each user with a list of items and returns that
  list ranked — the same equation above, evaluated for exactly those pairs.
* **`recommend(users, n_items)`** scores *every* item for each requested user
  in one batched matrix multiply and returns the top N by score. Each user can
  come with a list of items to leave out of the top N.

Both read the same input (a user id and a list of item ids per row) and
neither reads the training history, so the result does not depend on whether
the model was fit in memory, fit from files, or reloaded from a checkpoint.
For inference the equation is regrouped into a user side and an item side
(`RankFMModule.user_terms` / `item_terms` in
[`model.py`](../src/rankfm_torch/model.py)):

$$
\hat{y}(u, i) = \underbrace{w_i + \sum_q x^{I}_{i,q}\, w^{I}_q}_{\text{item bias}} + \Big\langle \mathbf{v}_u + \sum_p x^{U}_{u,p}\mathbf{v}^{U}_p,\; \mathbf{v}_i \Big\rangle + \Big\langle \mathbf{v}_u,\; \sum_q x^{I}_{i,q}\mathbf{v}^{I}_q \Big\rangle
$$

This is the same five terms, and it is what lets the caller supply feature
values at call time (`user_features` / `item_features`): a row for a known id
replaces the stored $\mathbf{x}$ for that call, and a row for an unknown id is
scored with the missing learned weights set to zero, as derived below.

* **`similar_items` / `similar_users`** rank other items/users by dot-product
  similarity in the (feature-augmented) latent factor space — items/users
  that tend to co-occur with similar users/items end up close together in
  this space, independent of the bias terms.

### Scoring a brand-new user

Ordinarily, a user id that was never present at the model's first `fit()` call
can't be scored at all: `score`/`recommend` map ids through a fixed
`IdIndex`, and there's simply no learned $\mathbf{v}_u$ for an id that isn't
in it (see the [`fit_partial` quirk](#training) — even incremental training
can't add one after the fact). This is true of the original `rankfm` too.

If that new user has **side features** matching the schema the model was
trained with, though, they can still be scored — not with their own learned
identity vector (there isn't one), but by treating them as if
$\mathbf{v}_u = \mathbf{0}$ and substituting into the full equation. Two of
the five terms vanish outright since they multiply by $\mathbf{v}_u$:

$$
\hat{y}(u_{\text{new}}, i) = w_i + \underbrace{\langle \mathbf{0}, \mathbf{v}_i\rangle}_{=\,0} + \sum_p x^{U}_{u_{\text{new}},p}\langle \mathbf{v}^{U}_p, \mathbf{v}_i\rangle + \sum_q x^{I}_{i,q}\, w^{I}_q + \underbrace{\sum_q x^{I}_{i,q}\langle \mathbf{v}^{I}_q, \mathbf{0}\rangle}_{=\,0}
$$

$$
\Longrightarrow\quad \hat{y}(u_{\text{new}}, i) = w_i + \sum_p x^{U}_{u_{\text{new}},p}\langle \mathbf{v}^{U}_p, \mathbf{v}_i\rangle + \sum_q x^{I}_{i,q}\, w^{I}_q
$$

This needs no new weights — only the caller-supplied feature vector
$\mathbf{x}^U_{u_{\text{new}}}$ and the model's already-learned $\mathbf{v}^U$,
$\mathbf{v}_i$, $w_i$, $w^I$. If that feature vector is itself all zeros (no
real side information available either), this degrades further to
$\hat{y} = w_i + \sum_q x^I_{i,q} w^I_q$ — a pure item-popularity ranking,
identical for every such user, which is the least-informative but still
well-defined fallback.

This is implemented in `RankFMModule.user_terms` (a user flagged as unknown
gets a zero latent vector) in [`model.py`](../src/rankfm_torch/model.py), and
exposed via the `user_features` parameter on `score()`/`recommend()`
(`rankfm.py`) — see
[`examples.md`](examples.md#11-features-at-inference-new-users-new-items-changed-values)
for a runnable example. `tests/test_cold_start_users.py` checks the $\mathbf{v}_u=\mathbf{0}$
substitution claim exactly, against `score_batch` itself. A few things worth
being explicit about:

* This is genuinely new capability, not something the original `rankfm` has
  in any form — it has no per-call feature parameter at all.
* A user id that's already known always uses its real learned $\mathbf{v}_u$.
  If it also has a row in `user_features`, that row replaces its stored
  feature values for the call; the zero-vector substitution only ever applies
  to ids absent from the trained index.
* It requires the model to have been fit *with* user features in the first
  place (`v^U` needs to be a meaningful, non-zero-initialized matrix for
  this to add anything beyond the item-popularity fallback), and the ad-hoc
  feature vector's column count must exactly match the number of user-feature
  columns used at fit time — a mismatch raises `ValueError` rather than
  silently misaligning columns.

### Scoring a brand-new item

The item side is the mirror image, passed as `item_features`. Unlike a user,
an item also has a learned bias $w_i$, so a new item needs *both* $w_i = 0$
and $\mathbf{v}_i = \mathbf{0}$ substituted. Every term involving either one
vanishes:

$$
\hat{y}(u, i_{\text{new}}) = \sum_q x^{I}_{i_{\text{new}},q}\, w^{I}_q + \sum_q x^{I}_{i_{\text{new}},q}\langle \mathbf{v}^{I}_q, \mathbf{v}_u\rangle
$$

That is the item-feature linear term plus the item-feature$\times$user
interaction. `RankFMModule.item_terms` appends new items after the trained
ones with a zero bias and zero latent vector, so `score` can rank a new item
in a user's list and `recommend` can return it in the top N. A few things
worth being explicit about:

* The model must have been fit with item features, and the column count must
  match; otherwise `ValueError`.
* A new item's score carries no popularity signal, because that lives in the
  $w_i$ it doesn't have. Its position relative to trained items depends on how
  much of their score comes from $w_i$ and $\mathbf{v}_i$, so treat it as a
  feature-match score, not a forecast of how the item will rank once trained.
* A new user scored against a new item has only $\sum_q x^{I}_{i_{\text{new}},q}\, w^{I}_q$
  left: the same value for every such user.
* `tests/test_inference_features.py` checks each of these formulas against
  `score` directly.

See [`examples.md`](examples.md) for runnable code covering all of the above.
