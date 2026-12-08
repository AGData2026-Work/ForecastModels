# Decision log

Every choice that could have gone another way, with the reason it went this way
and what it cost. Numbered so results can cite them.

Two categories:

- **D-01 to D-05** apply to both builds. They are about measuring honestly, and
  fix defects in the lost original rather than changing the models.
- **D-06 to D-14** are what makes Build 2 different from Build 1.

---

## D-01. The evaluation grid is read from the baseline file, never regenerated

**Decision.** `src/data.py:load_grid` reads `(market, origin, horizon)` straight
out of `07_panel_fe_forecasts.parquet`. `src/walkforward.py` contains no function
that invents origins.

**Why.** The baseline grid is not what it looks like. Its 432 distinct origin
dates appear weekly, but each market has its own sequence spaced exactly 28 days
apart, and the markets are staggered against each other so the union looks
weekly. Per-market counts: 111 or 112 origins for the twelve markets whose record
starts in 2015-09, and 98 for Biu, Damaturu, Gombe, Mubi and Potiskum, whose
price record starts a year later. Only six distinct market-sets occur across all
432 origins, rotating on a 4-week cycle.

The lost original built one global 4-weekly sequence for all markets at once
(`make_protocol_origins(df["date"], spacing, ...)` in the surviving
`run_protocol.py`). Joined against the baseline that keeps 558 of 1,601 pairs, and
the prior session's own notes record the consequence: a headline that moved from
"+14% versus the incumbent" to "−25%" while the model barely changed, because the
comparison set moved underneath it.

**Cost.** None. Reading the grid is strictly less code than generating it.

**Effect.** 1,592 of 1,601 pairs per horizon are scored, with zero windows
skipped for missing inputs (verified in `cleaning_log.json`). The remaining nine
go under D-02.

---

## D-02. Nine rows with target 2019-04-24 are dropped

**Decision.** `drop_target_dates: ["2019-04-24"]` in both configs.

**Why.** 2019-04-24 is one of fifteen weeks where every market's price is null in
`panel_weekly.parquet`. The baseline file nonetheless reports an `actual` for the
nine market-horizon rows whose target lands there, so those actuals came from
somewhere the panel does not contain. Scoring against a target we cannot verify
is worse than losing a fraction of a percent of the grid.

The other fourteen outage weeks (2014-01-01, a run from 2014-04-30 to 2014-07-16,
2014-10-01, 2015-04-01) all sit before the first origin and never reach the
evaluation.

**Cost.** The pair set is kept rectangular across horizons, so dropping nine rows
also drops the two sibling horizons of the same nine `(market, origin)` pairs:
27 of 4,803 rows, 0.56%. Ragged pairs would let a market's h=4 and h=13 numbers
rest on different origin sets, which is the D-01 error in miniature.

**Note for the record.** This makes the incumbent's MAE in this repo differ in
the third significant figure from a figure computed on the full 1,601. Both are
correct for their own grid. `paired_metrics.csv` recomputes the incumbent on the
same 1,592 pairs as the challenger, every time, so no comparison in this repo
ever crosses grids.

---

## D-03. Aba trains in Build 2 but is never scored

**Decision.** `train_markets: scored_only` in Build 1 (15 markets);
`train_markets: all_in_panel` in Build 2 (16 markets, 15 scored).

**Why.** Section 8.5 of `PROJECT_HANDOFF.md` is the governing prediction about
this whole line of work: for neural forecasting the binding constraint is the
number of series, not the number of rows. Aba is a sixteenth series with 430
observed weeks sitting unused in the panel. A pooled model with a market
embedding can absorb it at the cost of eight embedding parameters, and it is
excluded from scoring, so it cannot flatter the comparison. If the number-of-
series argument is right, adding a series is the cheapest available test of it.

Build 1 excludes it to stay faithful to the original.

**Cost.** Aba's price record has a 139-week interior gap and 46 proxy-filled
weeks, the worst of any market. If it is noisy enough to hurt, that will show as
Build 2 doing worse at h=4 where the pooled fit matters most.

---

## D-04. Where the context file and the surviving code disagree, the code wins

The prior session's context file describes the original build in prose. Three of
its claims are contradicted by `run_protocol.py`, which is the code that ran.

| Claim in the context file | What the code shows | Resolution |
|---|---|---|
| "Every origin retrained from scratch on data strictly before it" (§2.3) | `--retrain-every 26` default, and a docstring saying per-origin retraining "is not affordable" | Build 1 refits every 26 weeks (`retrain_every_weeks: 26`). Not leakage; a stale fit is the harder test |
| "Per-horizon scaler fit on training data only" (§2.3) | `standardise()` is applied to inputs only; `ytr` reaches `train_one` raw | Build 1 leaves targets unscaled (`scale_targets: false`). Build 2 scales them (D-07) |
| "26,300 parameters" for both RNN and GRU (§2.1) | impossible: at equal hidden size a GRU has three times the recurrent parameters of a tanh RNN | Not reproduced. This repo reports actual counts: 9,859 (Build 1 RNN), 20,739 (Build 2 GRU with flat features). See D-05 |

---

## D-05. Parameter counts are reported, not targeted

**Decision.** Take the documented architecture (lookback 52, hidden 64,
embedding 8) and report whatever parameter count follows.

**Why.** The context file's 26,300 figure cannot be right for both
architectures simultaneously, so it cannot be used as a reconstruction target.
Chasing it would mean inventing capacity the original may not have had.

**Effect.** The parameters-per-training-window ratio, which is the quantity §8.5
actually cares about, is now computed from the run rather than asserted.
`run_metadata.json` carries `n_params` and `param_breakdown` for every run, and
`training_log.csv` carries `n_train` per cut, so the ratio is auditable at every
refit rather than quoted once.

---

## D-06. Build 2 adds explicit lag-52 anchors, one per horizon

**Decision.** `explicit_lag52: true`. Six flat features:
`log(P[t+h-52]) - log(P[t])` for each of h = 4, 13, 26, plus
`log(P[t+h-52]) - log(P[t-52])` for each.

**Why.** This is the largest single expected gain, and the reason is structural
rather than empirical.

The incumbent uses a lag-52 regressor with its own coefficient, so it cannot fail
to use last year's same-week price as a level anchor. At h = 26 that anchor is
still *observed data from before the origin*, which is why the incumbent keeps a
seasonal foothold at six months while a recurrent network extrapolates from
hidden state.

The networks did have lag-52 inside their 52-week lookback. What they lacked was
any pressure to treat it as an anchor. To use it, the year-ago value has to
survive 51 subsequent hidden-state updates in a cell whose memory decays by
construction, and be legible in a fixed-size final state that also has to carry
the 51 more recent weeks. As a flat feature the gradient path length is one.

The multi-horizon head sharpens this. All three horizons are emitted from the
same final hidden state, but each horizon's seasonal anchor sits at a different
position in the window:

| horizon | target | year-ago anchor | position in the 52-week window |
|---|---|---|---|
| h=4 | P(t+4) | P(t−48) | step 4 |
| h=13 | P(t+13) | P(t−39) | step 13 |
| h=26 | P(t+26) | P(t−26) | step 26 |

One shared vector would have to encode three differently-positioned anchors and
each head learn to read the right one. Three explicit scalars hand each head its
own.

Fourier terms are not a substitute and were never removed. `sin1, cos1, sin2,
cos2` are deterministic functions of calendar position, identical in 2017 and
2024; they encode the average seasonal shape in four parameters. Lag-52 carries
the realised value from that specific week last year: that year's harvest timing,
that market's particular shock, the level it was operating at. Two years with
identical Fourier values can have lag-52 values 200 NGN/kg apart.

**No look-ahead.** `t + h − 52 ≤ t` whenever `h ≤ 52`, so every anchor is
observed at the origin. The check is in `build_flat`, which returns a failure flag
rather than a value when the anchor index is out of range.

**Cost.** Six parameters. Windows now need 52 weeks of history plus a year before
that for the `t-52` term, which pushes the earliest usable training window later;
`min_train_windows` guards against a cut being served by too small a fit.

---

## D-07. Build 2 scales targets per horizon

**Decision.** `scale_targets: true`. Mean and standard deviation per horizon, fit
on training windows only, inverted before prices are recovered.

**Why.** The loss is Huber over a three-element output vector. Log-returns at
h = 26 have a much wider spread than at h = 4, simply because six months of price
movement exceeds one month's. With unscaled targets a single loss treats a large
h=26 error as more important than a large h=4 error in the same proportion as the
raw variances, so the gradient budget is allocated by horizon variance rather
than by anything anyone chose. Worse, Huber's delta of 1.0 is a fixed
threshold in target units: with unscaled log-returns almost every h=4 residual is
inside the quadratic region and a larger share of h=26 residuals fall in the
linear region, so the two horizons are effectively fitted under different loss
functions.

Standardising per horizon makes delta mean the same thing at every horizon.

**Cost.** One more object to invert correctly. `Scaler.y_inverse` is applied
before `p0 * exp(yhat)`; the smoke run confirms recovered prices land in the right
magnitude.

---

## D-08. Build 2 purges the validation split

**Decision.** `purge_weeks: 78`, with automatic fallback to 39 then 0 if purging
would leave fewer than `min_train_windows` training rows. Applied value is logged
per cut in `split_log.csv`.

**Why.** Both builds split training windows chronologically, 85% train and 15%
validation, and early stopping is the load-bearing regulariser in Build 1: it is
the only one the original configured. That makes the honesty of the validation
signal important.

With a 52-week lookback and a 26-week maximum horizon, an unpurged split leaks in
two directions at once. The last training windows and the first validation
windows share up to 51 weeks of identical input. And the last training windows'
targets land up to 26 weeks after their origin, which is inside the validation
block's input period. So the epoch chosen as "best" is chosen partly on data the
fit has already seen. 78 weeks is 52 + 26: enough to break both overlaps.

**Cost.** Real, and worst at the early cuts where training data is thinnest. In
the smoke run the fallback engaged at 39 weeks for the first three cuts. That is
why the fallback exists and why it is logged rather than silent.

---

## D-09. Build 2 adds dropout and weight decay

**Decision.** `head_dropout: 0.2`, `input_dropout: 0.1`, `weight_decay: 1e-4`.

**Why.** Build 1 has exactly one deliberate regulariser, early stopping. Its
other two protections are incidental: capacity is limited by design choices made
for other reasons (pooling across markets rather than fitting 15 separate models;
an 8-dimensional embedding rather than 15 independent fits), and the log-return
target makes memorising price levels structurally impossible. Dropout appears
nowhere in the surviving code or the context file's architecture description.

The ratio D-05 exposes is the reason it matters. Roughly four training windows
per parameter is not a regime where one early-stopping criterion, evaluated on a
partly self-referential validation slice (D-08), can be relied on alone.

**Cost.** Two more knobs. Both are set to conventional values rather than tuned,
because tuning them against the walk-forward is precisely the overfitting the
change-control rule exists to prevent (§8.5).

---

## D-10. Build 2 uses cosine learning-rate decay and a lower initial rate

**Decision.** `lr: 3e-3` with `lr_schedule: cosine` over `epochs: 200`, patience
25. Build 1 keeps `lr: 5e-3` flat, 80 epochs, patience 15.

**Why.** 5e-3 is high for a recurrent net on ~6,000 windows; with a flat rate and
patience 15 the run can stop while still bouncing rather than because it has
converged. Decaying to near zero lets the late epochs settle. The lower start
plus longer patience is the standard trade: more epochs, less chance the stopping
decision is noise. The prior session recorded seed spread at h=26 exceeding the
margins under discussion, which is the signature of stopping on noise.

**Cost.** Roughly two and a half times the epochs per fit.

---

## D-11. Build 2 uses seven seeds and aggregates by median

**Decision.** `seeds: [0..6]`, `seed_aggregation: median`. Build 1 keeps two
seeds and the mean.

**Why.** The prior session's own recommendation was five to ten seeds because
seed spread at h=26 was larger than the differences being argued about. Two seeds
cannot distinguish a model difference from an initialisation difference. Median
rather than mean because a single diverged seed shifts a two-point mean by half
its error and a seven-point median not at all.

`seed_variance.csv` reports per-seed metrics and `predictions_paired.csv` carries
`pred_sd` per row, so the spread is reported rather than averaged away.

**Cost.** 3.5x the compute of Build 1 per cut, compounding with D-14's tighter
cadence.

---

## D-12. Build 2 weights recent windows more heavily

**Decision.** `recency_half_life_weeks: 156` (three years). Exponential weight in
the loss, uniform in Build 1.

**Why.** Prices in the panel run from 28.4 to 1,221.6 NGN/kg and most of the
climb is 2023-24. Diesel over the same panel runs from 101.68 to 1,930.79, a
consequence of the subsidy removal. Equal weighting asks one parameter set to
describe both the pre-2020 regime and the post-2023 one. A three-year half-life
tilts the fit toward the recent regime while keeping the older data, which is
still the only evidence about seasonal shape and therefore cannot be discarded.

Note the log-return target already removes the *level* problem. This addresses
the separate question of whether return *dynamics* changed, which differencing
does not fix.

**Cost.** Effective sample size falls. If the older data was in fact informative
about dynamics, this hurts, and it will show up as Build 2 losing ground at h=4
where short-run dynamics dominate.

---

## D-13. Hidden size is held at 64 in both builds

**Decision.** `hidden: 64` everywhere, exposed as `--hidden` for a manual sweep.

**Why.** Capacity is a plausible lever, but sweeping it inside the walk-forward
would make Build 2's result partly a product of architecture search against the
evaluation set. Holding it fixed keeps Build 2 versus Build 1 a clean test of the
other twelve changes. If a sweep is wanted it should be run as a separate
exercise on a training-only holdout and reported as such.

**Cost.** Build 2 may be leaving accuracy on the table. Stated rather than
quietly captured.

---

## D-14. Build 2 refits every 13 weeks instead of 26

**Decision.** `retrain_every_weeks: 13`.

**Why.** Halving staleness is the cheapest remaining improvement and it aligns
the refit cadence with the quarterly review cadence in §5.2, so the evaluation
mirrors how the model would actually be maintained.

**Cost.** Doubles the number of fits. Combined with D-11 that is 7x Build 1's
compute per unit of grid.

---

## D-15. Both driver conventions are run, and only one of them can be compared to the incumbent

**Decision.** Every build runs twice, `--convention unconditional` and
`--convention conditional`. Under `conditional`, twelve flat features carry
driver movement over the forecast window: diesel and upstream-price log-returns
from origin to target, and mean rainfall and NDVI over the interval.

**Why, and why it matters more than it looks.** The script that produced
`07_panel_fe_forecasts.parquet` was not available, so which convention the
incumbent used had to be inferred. `src/diagnose_convention.py` rebuilds panel FE
both ways and compares. The evidence points clearly to conditional; the numbers
and the caveats are in `docs/CONDITIONAL_CONVENTION.md`.

The consequence is a governance point, not a modelling one. The unconditional arm
is the only one that describes deployment, but the incumbent has no unconditional
counterpart, so the change-control gate can only be adjudicated on the
conditional arm. `paired_metrics.csv` is produced for both; `change_control.json`
should be read from the conditional arm until an unconditional incumbent exists.

**Cost.** Doubles the run matrix to eight runs. Stated in
`docs/CONDITIONAL_CONVENTION.md` rather than buried: a conditional number is not
an achievable accuracy, it is an upper bound conditional on perfect driver
foresight.

---

## D-16. Version 1 discontinued, 28 August 2026

**Decision.** No further runs of either architecture at version 1. Version 2 only
going forward.

**Why.** Version 1 exists to reproduce a lost original and that job is done. Its
results are recorded in the Week 0 status note and its outputs are archived.
Running it further consumes compute without answering a live question.

**What is retained and why.** `configs/build1.yaml`, the four version 1 output
folders, and the version 1 figures in the status note. These are the only
evidence of what the nine version 2 changes did, and one of those effects is
still open: version 1 calls direction correctly at three months 68.5 and 68.9
per cent of the time against version 2's 60.3 and 62.1. That gap is the basis
for the build 3 hypothesis, that version 2's regularisation flattened its
predictions. Discarding the evidence would leave the hypothesis unsupported.

**Cost.** None to compute. If the directional question is ever settled against
build 3, version 1 becomes reproducible from the archived config.

---

## D-17. Origin date filter closed: `drop_target_dates` now drops by origin too

**Decision.** `load_grid` in `src/data.py` masks on `f["target"].isin(bad) |
f["origin"].isin(bad)`, not `target` alone. The log key is renamed
`dropped_by_date_filter` (was `dropped_by_target_filter`) so it does not claim to
be target-only when it is not; `src/run.py`'s reader was updated in the same edit.

**Why.** 2019-04-24 is a full-panel outage week (D-02). The target-only mask
caught the nine rows whose *target* lands there, but missed six more whose
*origin* week is 2019-04-24: those forecasts are issued from a week with no
recorded panel price, so the input side of those windows is exactly as
unverifiable as the target side was. `load_grid('data/07_panel_fe_forecasts.parquet',
[4,13,26], ['2019-04-24'])` now reports 1,590 pairs and 15 dropped rows, up from
1,592 and 9.

**Cost.** Six more of 1,601 pairs dropped, 0.37 percentage points on top of D-02's
0.56%. `audit.py` reports the full 1,601-row grid and is not itself affected by
`drop_target_dates`; it was re-run only to confirm `load_grid` still executes
without error after the mask change, which it does. The expected effect on a
full walk-forward, not yet re-run at time of writing, is MAE rising by 0.018,
0.033 and 0.046 NGN/kg at h=4, 13, 26 with reported figures unchanged to two
decimal places; this is a defensibility fix, not an accuracy fix, and a result
that barely moves after it is the expected outcome, not a sign the fix failed.

---

## D-18. Training loss logged alongside validation loss

**Decision.** `train_one` in `src/model.py` now records `{epoch, train_loss,
val_loss, train_loss_subsampled}` every epoch and returns it as `history` in the
info dict. `run.py` writes it to `epoch_log.csv` in each run directory, one row
per (cut, seed, epoch). Training-loss evaluation subsamples to a fixed 4,000
rows, drawn once per fit, whenever `n_train > 8000`; `train_loss_subsampled`
records when that happened so a downstream reader knows the two losses in a row
are not always computed on the same-sized set.

**Why.** Build 1's Week 0 diagnosis (under-learning versus overfitting, the
premise behind the Build 3 hypothesis in D-16) had to be inferred from
validation loss alone, because training loss was never recorded. The two losses
answer different questions: a gap between them with training falling and
validation rising is overfitting, both high and flat is under-learning. Without
`train_loss`, the diagnosis rested on the shape of validation loss alone, which
is consistent with either failure mode.

**Verified.** Smoke run of `build2.yaml` RNN unconditional produced
`epoch_log.csv` with columns `cut, seed, epoch, train_loss, val_loss,
train_loss_subsampled`, four rows per (cut, seed) matching the smoke epoch
count.

**Incident during verification, and the fix.** Running that smoke-test
verification with the command given in the work order writes to
`outputs/build2_best_practice/RNN_unconditional/`, the same path the real
35-cut production run already occupied, with no smoke-specific suffix. It
overwrote that run's `forecasts.csv`, `training_log.csv`,
`predictions_paired.csv` and related files with the 3-cut, 1-seed, 4-epoch
smoke output. `outputs/` and `logs/` are both gitignored, so there was no git
history to recover from; the other three build2 run directories were
unaffected (confirmed by directory size and modification time). The original
console log survived at `logs/build2_best_practice_RNN_unconditional.log` and
was copied to `..._pre_D17.log` before the rerun; it records the pre-D17
headline: h=4/13/26 challenger MAE 17.76/34.46/50.59, direction 56.4/60.3/57.4%,
n=1592, 35 cuts. The run was redone in full
(`--config configs/build2.yaml --kind RNN --convention unconditional --device
cpu --threads 0`) to restore it; it is not bit-identical to the original
because D-17 changed the grid under it (1,590 pairs, not 1,592), so the new
numbers carry both the D-17 grid fix and the D-18 logging addition, not D-18
alone. Anyone diffing this run against the Week 0 status note should expect
that combined effect, not D-18 in isolation.

**`run.py` should gain a smoke-specific output suffix** so this cannot recur;
not implemented here because expanding scope beyond Task 2's stated change was
not asked for. Flagged for whoever picks this up next.

**Cost.** One column set per epoch, four training-set forward passes at the
worst (largest-cut, most-seeds) point instead of one, since the training loss
now needs a fresh forward pass every epoch on top of the existing validation
pass; capped by the 4,000-row subsample so it does not scale with the largest
cuts' full training set (nearly 5,000 windows by cut 35).

---

## D-19. Directional accuracy at h=26 unconditional is void against the always-up benchmark

**Decision/finding.** `src/directional_benchmark.py` compares each run's
directional accuracy against the share of windows in which the price actually
rose (or fell), not against 50%. Prices trend upward across the panel (65.4%
of h=26 windows rose in the pairs `RNN_unconditional`/`GRU_unconditional`
score against), so 50% was never the right reference.

**Result.** At h=26, both unconditional-arm models score below the always-up
share: GRU 54.3% directional accuracy against a 65.4% always-up share, RNN
57.3% against 65.35%. An "always predict up" rule with no model at all calls
direction better than either network does at six months. h=4 and h=13
unconditional, and all three horizons conditional, clear their respective
always-up/always-down benchmarks with margins of 0.75 to 16.1 percentage
points. Full breakdown, including per-period and per-market scopes, in
`outputs/directional_benchmark.csv`.

**Consequence.** The unconditional arm is the one that describes deployment
(D-15); any six-month directional claim made from it is void as currently
reported and needs correcting wherever it appears, including any prior
reference to build 2's 60.3/62.1% h=13 direction being read as evidence of
skill without the corresponding always-up share alongside it. The h=13
figures do clear their benchmark (60.4% and 62.1% against a 59.6% always-up
share) but only by 0.75 and 2.5 points, on the seed-median prediction. No
seed-level spread of directional accuracy itself has been computed (D-18's
`seed_variance.csv` carries per-seed MAE, not per-seed direction), so whether
a 0.75-point margin survives seed choice is open and should be checked before
the h=13 unconditional claim is quoted without qualification.

**Cost.** None to compute; this is a five-minute check against data already
produced. Not run earlier because directional accuracy had not been
questioned against anything but 50%.

---

## D-20. Seed-to-seed spread of the headline metric, and per-market verdict stability

**Decision/finding.** `src/seed_analysis.py` computes MAE per seed (not the
spread of individual predictions, which `pred_sd` already reports and which
is a different, smaller number), the median-ensemble MAE, a margin-to-noise
ratio (margin over naive divided by the standard deviation of per-seed MAE),
a seed-count curve, and, per market, whether the beats-naive verdict changes
depending on which single seed's fit is used.

**Result.** Both unconditional-arm h=4 runs have a margin over naive below
one seed-MAE standard deviation: GRU 0.86, RNN 0.63. Every other run/horizon
clears 1 comfortably (2.1 to 24.9). The seed-count curve has flattened by
k=7 everywhere (mean ensemble MAE moved under 0.5% from k=6 to k=7), so
seven seeds looks adequate for the aggregate metric.

Per-market verdict stability is worse than the aggregate numbers suggest. At
h=4 unconditional, 9 of 15 markets (GRU) and 10 of 15 (RNN) change their
beats-naive verdict depending on which single seed is used; at h=26
unconditional, 9 of 15 (GRU) and 7 of 15 (RNN). Conditional is far more
stable: 0 to 3 of 15 markets flip at any horizon. Full detail in
`outputs/seed_analysis.csv` and `outputs/seed_count_curve.csv`.

**Consequence.** A per-market ranking or claim ("this market beats the
incumbent") drawn from the unconditional arm at h=4 or h=26 is not defensible
as reported: a majority of markets' verdicts are a coin flip over which of
the seven fitted seeds happened to be looked at. The seed-median aggregation
already in `run.py` (D-11) is the right response to this, and is being used;
the finding here is that per-market publication needs the same treatment
applied per market, not inferred safe because the pooled run uses it. h=13
unconditional and the whole conditional arm are comparatively stable (0 to 6
flips of 15).

**Cost.** None to compute beyond reading data already on disk. The seed-count
enumeration is exact (all C(7,k) subsets, at most 35) rather than a
random sample, so it is exhaustive at this seed count and would need to
change if the seed count grows past roughly 10-12, where C(n,k) stops being
cheap to enumerate in full.

---

## D-21. Reproducibility confirmed; proxy-target sensitivity is small

**Reproducibility.** `build2.yaml` RNN unconditional, smoke settings, run
twice from a `git worktree` checked out at the `pre-fixes` tag (the code as
it stood before any Task 1-2 fix in this session), same data, same seeds,
default (unpinned) thread count. `diff -rq` between the two output
directories: zero differences, every file byte-identical, including
`forecasts.csv`'s raw per-seed floating point predictions. The determinism
claim holds, at least under CPU execution with the thread configuration used
here; this does not test GPU/MPS determinism, which was not exercised.

**Proxy-target sensitivity.** `src/proxy_sensitivity.py` reuses
`error_analysis.py`'s existing panel join and reruns `aggregate()` with rows
where `is_proxy_target` is true excluded, then reports the shift per run and
horizon. 132 of 1,592 (or 1,590 for `RNN_unconditional`, D-17) scored rows
per run have a proxy-filled target actual, 528 across the four runs, 2.76%
of all scored rows. Excluding them shifts challenger MAE by +0.13 to +0.31
NGN/kg (always worse, i.e. proxy-filled actuals are on average slightly
easier to hit) and directional accuracy by at most 0.28 percentage points
in either direction. Full table in `outputs/proxy_sensitivity.csv`.

**Note on the "233" figure in the work order.** That count does not match
`is_proxy_target` alone (132 per run). It is close to rows proxy-filled at
target *or* origin (231 measured here), which is a different, wider
definition than the task's stated instruction to exclude on `is_proxy_target`.
The rescoring here follows the instruction as written (target only); anyone
reconciling this against the "233" figure should check which definition it
was computed under.

**Consequence.** Neither check changes a headline figure. Proxy sensitivity
is small enough that no reported MAE or direction figure needs a proxy
caveat beyond what is already logged in `Cleaning_Log`.

**Cost.** None; both are read-only checks against data already produced.

---

## D-22. New convention: `conditional_exog`, realised weather and fuel without upstream price

**Decision.** `--convention conditional_exog` in `src/run.py`. `build_flat` in
`src/data.py` gained `realised_upstream: bool = True`; when false, the
realised-driver block still supplies diesel log-return and mean rainfall/NDVI
over the forecast window, but not the neighbouring market's realised price
return. `flat_feature_names` takes the same parameter so
`run_metadata.json` cannot misreport what the model saw.
`use_realised = convention.startswith("conditional")`,
`realised_upstream = (convention == "conditional")`, so the existing
`conditional` arm is unchanged and `conditional_exog` is the new middle arm.

**Why.** The upstream feature in the `conditional` arm is another market's
maize price over the forecast window, which is closer to supplying part of
the answer than to supplying next season's rainfall. Separating it from the
other three realised drivers (fuel, rainfall, NDVI, none of which are maize
prices) tells us what share of the foreknowledge advantage the upstream
price alone was providing versus genuinely exogenous weather/fuel foresight.

**Verified before training.** Flat feature counts: unconditional 6,
`conditional_exog` 15, `conditional` 18, matching the specification exactly.
Smoke run confirmed `run_metadata.json`'s `flat_feature_names` lists the
9 realised names (diesel + rain + NDVI per horizon, no upstream) and
`n_flat_features: 15`; head parameter count rose from 10,243
(unconditional, 6 flat) to 10,819 (`conditional_exog`, 15 flat), consistent
with 9 extra scalar inputs into a 64-wide head layer.

**Cost.** Two more full runs (RNN, GRU) at the full grid, ~40 min each on
this machine per the original estimate for a comparable run.

**Result, both architectures run, and it is not what "what share of the
advantage" implies.** `conditional_exog` is worse than `unconditional` at
every horizon for both architectures, not merely worse than full
`conditional`:

| h | RNN uncond | RNN exog | RNN cond | GRU uncond | GRU exog | GRU cond |
|---|---|---|---|---|---|---|
| 4 | 17.78 | 18.68 | 14.65 | 17.64 | 18.65 | 14.57 |
| 13 | 34.49 | 40.93 | 25.52 | 34.24 | 40.49 | 25.27 |
| 26 | 50.63 | 67.13 | 37.95 | 53.69 | 60.83 | 38.25 |

(challenger MAE, NGN/kg, full grid). The gap between `exog` and
`unconditional` grows with horizon and is largest for RNN at h=26 (67.13 vs
50.63, 32% worse). The question this task set out to answer -- "what share
of the foreknowledge advantage was the upstream price alone providing" --
does not have a percentage-split answer, because the premise that
`conditional_exog` sits between `unconditional` and `conditional` is false
here. The upstream feature is not contributing part of the benefit; without
it, the other three realised drivers (diesel, rainfall, NDVI) make the
model worse than having no forecast-window driver information at all.

**Interpretation offered, not asserted.** Diesel and rainfall/NDVI realised
values are weaker, noisier predictors of a maize price than another maize
price is. Upstream may have been doing double duty: supplying its own
information and anchoring the other three so the head does not overfit
three weak, forecast-window signals in the same 15-feature-vs-64-hidden-unit
regime that D-05/D-09 already flag as parameter-thin. This is offered as a
plausible mechanism, not confirmed; distinguishing it from an interaction
with build 2's regularisation (calibrated against the 18-feature
`conditional` set, not 15-feature `conditional_exog`) would need a separate
run and is not done here.

---

## D-23. Build 3: remove the overfitting safeguards, raise capacity

**Decision.** `configs/build3.yaml`, copied from `build2.yaml` with six
changes and nothing else: `hidden: 128` (was 64), `head_dropout: 0.0` (was
0.2), `input_dropout: 0.0` (was 0.1), `weight_decay: 0.0` (was 1e-4),
`recency_half_life_weeks: null` (was 156, uniform weighting confirmed by
`walkforward.recency_weights`'s existing `None`/`0` -> uniform branch),
`purge_weeks: 26` (was 78).

**Why.** Four of build 2's changes (D-08 purge, D-09 dropout/weight decay,
D-12 recency weighting) were added against overfitting. The Week 0
diagnostics point at under-learning instead: 7-11% of price movement
explained, predictions varying a third to two thirds as much as reality, and
more training data not helping. Removing them together is deliberate, not
six independent bets: all six were justified by the same overfitting premise,
so testing that premise means removing all six at once. Doing them one at a
time would take six runs to answer one question that one run can answer
directly, at the cost of not knowing which of the six mattered if the result
changes.

**Success criterion, fixed before looking.** Build 3 succeeds only if
directional accuracy at h=13 rises above build 2's 60.3% (RNN) and 62.1%
(GRU) *while average error does not worsen*. Error improvement alone is not
success: a flatter forecast lowers MAE while sinking direction, which is the
failure mode already visible in build 2 (D-19).

**Verified before training.** Smoke run, RNN unconditional: purge applied at
the full 26 weeks with no fallback (`split_log.csv`), 36,739 parameters (up
from 10,243 at hidden=64), pipeline runs end to end.

**Cost.** Two full runs (RNN, GRU unconditional), ~50 min each per the
original estimate, longer than build 2 because capacity is doubled. If
direction recovers, `conditional_exog` runs follow for build 3 as well
(not run here yet).

**Result: success, both architectures, by the criterion fixed above.**

| h | RNN b2 MAE | RNN b3 MAE | RNN b2 dir% | RNN b3 dir% | GRU b2 MAE | GRU b3 MAE | GRU b2 dir% | GRU b3 dir% |
|---|---|---|---|---|---|---|---|---|
| 4 | 17.78 | 16.91 | 56.47 | 59.51 | 17.64 | 16.47 | 56.97 | 59.94 |
| 13 | 34.49 | 31.71 | 60.37 | **61.96** | 34.24 | 30.88 | 62.07 | **63.01** |
| 26 | 50.63 | 49.07 | 57.30 | 55.67 | 53.69 | 48.74 | 54.30 | 56.06 |

At h=13, the horizon the success criterion is fixed on: both architectures'
direction rises above their own build 2 figure (RNN 60.37% -> 61.96%, GRU
62.07% -> 63.01%) while MAE falls, not rises, at every horizon for both
architectures. h=26 direction is mixed (RNN falls 57.30% -> 55.67%, GRU
rises 54.30% -> 56.06%), but the criterion was fixed on h=13 specifically,
before looking, and both architectures clear it there.

**Consequence.** Per the source task's own trigger -- "if direction
recovers, run `conditional_exog` for build 3 as well" -- that follow-up is
launched (`configs/build3.yaml`, `--convention conditional_exog`, RNN and
GRU). Given D-22's `conditional_exog` result for build 2 (worse than
unconditional for both architectures), whether that holds, reverses, or
is unaffected under build 3's higher capacity and lighter regularisation is
now an open, answerable question rather than an assumption carried over
from build 2.

**Answered: the pattern holds under build 3 too.** RNN build3
`conditional_exog` MAE 17.20/34.52/58.57 versus `unconditional`
16.91/31.71/49.07 -- worse at every horizon. GRU build3 `conditional_exog`
17.54/35.56/54.88 versus `unconditional` 16.47/30.88/48.74 -- worse at
every horizon again. Four of four architecture/build combinations now show
`conditional_exog` underperforming `unconditional`. This rules out D-22's
tentative "regularisation calibrated for the wrong feature count"
explanation as the sole cause, since build 3 removes exactly that
regularisation and the pattern is unchanged: something about the
diesel/rainfall/NDVI realised-driver features without the upstream anchor
is a net negative for this architecture family regardless of capacity or
regularisation. Worth investigating on its own terms rather than folded
into the capacity/regularisation question build 3 was designed to answer.

---

## D-24. Split conformal intervals, and 2023-24 coverage breaks down as expected

**Decision.** `src/intervals.py`, per run and horizon: origins split
chronologically (never shuffled) into calibration (first 60% of distinct
origin dates) and test (the rest); residuals normalised by origin price
before the finite-sample split-conformal quantile is taken
(`k = ceil((n+1)(1-alpha))/n`); interval = pred +/- qhat * origin_price.
**The 60/40 calibration/test split is a default I chose, not specified in
the source task** -- it is not the same split as the three reporting
regimes (2015-19/2020-22/2023-24) below, which are a separate, coarser
bucketing applied on top for the regime-uncertainty report.

**Headline (test portion, out-of-sample).** Realised coverage tracks nominal
reasonably across all twelve run/horizon combinations: 72.1-93.6% against an
80% nominal at alpha=0.20, 87.3-93.6% against 90% at alpha=0.10. Mean width
in NGN/kg rises with horizon as expected (roughly 70-100 at h=4 to 210-315
at h=26) and is wider for the unconditional arm than conditional at every
horizon, since the model is doing more work without driver foreknowledge.

**Regime breakdown, the more informative view.** 2015-19 is 100%
calibration by construction (it is the earliest data, so the chronological
split puts nearly all of it before the cutoff) and 2023-24 is 0% calibration
everywhere, fully out-of-sample. Coverage there is the real test of the
method, and it fails for the unconditional arm exactly where the Week 0
diagnostics would predict: GRU-unconditional h=26 realised coverage 60.06%
against 80% nominal (20-point gap), h=13 67.94% (12-point gap), RNN-
unconditional h=4 64.71% (15-point gap). The conditional arm's 2023-24
coverage stays close to nominal throughout (76.9-86.5%), consistent with
driver foreknowledge absorbing part of the regime shift that the
unconditional arm cannot see coming. Full table in
`outputs/intervals_by_regime.csv`; reported as found, not widened to hide
the gap, per the task's own instruction.

**Three uncertainty components, reported separately.**
- *Model* (seed spread, from D-20/Task 4): 0.13 to 2.08 NGN/kg standard
  deviation of MAE across seeds -- small next to the other two.
- *Data* (conformal width): 71 to 315 NGN/kg mean interval width depending
  on run and horizon -- the dominant term by roughly two orders of
  magnitude over model uncertainty.
- *Regime* (coverage by period): holds near nominal in 2015-19 and 2020-22,
  breaks down in 2023-24 for the unconditional arm as above.
Collapsing these into one number would have hidden that regime uncertainty,
not model uncertainty, is where this method's assumptions are weakest.

**Per-market caution honoured.** No per-market quantile is fit; every
market uses the pooled (run, horizon) qhat. `outputs/intervals_by_market.csv`
reports each market's realised coverage under that pooled interval as a
diagnostic, not a separately calibrated guarantee -- a per-market scale
factor (mentioned as the intended refinement in the source task) is not
implemented here.

**Cost.** None to compute beyond reading existing run outputs; no
retraining. The 2023-24 finding is a reason for caution about deployment in
the current or a future regime shift, not a defect in the interval method
itself -- split conformal's marginal coverage guarantee is unconditional
over the calibration distribution and is not expected to hold under
distribution shift, which 2023-24 is.

---

## D-25. Driver forecasts, first cut, and a mandated method that loses to carry-forward

**Decision.** `src/data.py` gains `climatology_forecast`, `diesel_forecast`
(random walk with drift or carry-forward), and
`upstream_forecast_seasonal_naive`, all computable at the origin with no
look-ahead (climatology uses only years strictly before the origin;
seasonal-naive for upstream uses `target - 52 <= origin` whenever h <= 52,
so it never reaches past the origin). `build_flat` gained
`driver_source: "realised" | "forecast"`; a new `--convention
forecast_drivers` in `run.py` uses the forecast path for all four driver
quantities (diesel, upstream, rainfall, NDVI), the same shape as
`conditional` (18 flat features) but with every value something the model
could actually have at deployment time. `flat_feature_names` prefixes
`forecast_` instead of `realised_` under this convention so
`run_metadata.json` cannot misreport a forecast as a realised value (a bug
caught and fixed during this task, before any run used it).

**Diesel method, validated as instructed.** Random walk with drift beats
plain carry-forward at every horizon and pooled: MAE 49.196 vs 53.157
NGN/kg pooled, winning at h=4 (22.82 vs 23.11), h=13 (47.24 vs 50.39), and
h=26 (77.52 vs 85.97). `DIESEL_FORECAST_METHOD = "rw_drift"` in `data.py`
matches this result; `src/driver_forecasts.py` reruns the comparison and
prints a reminder to check the two stay consistent if the panel changes.

**Rainfall and NDVI climatology, confirmed strongly seasonal.** Climatology
beats carry-forward by a wide margin at every horizon: rainfall MAE 4.3-5.0
vs 10.2-37.8; NDVI 0.018-0.019 vs 0.059-0.252. Consistent with the task's
own expectation that strongly seasonal variables should beat carry-forward
substantially.

**Finding not asked for but discovered: upstream seasonal-naive loses to
carry-forward, badly, at every horizon.** MAE 60.7 vs 20.1 (h=4), 67.0 vs
39.0 (h=13), 80.4 vs 56.3 (h=26) NGN/kg -- carry-forward is 2-3x more
accurate. The source task specifies seasonal-naive for upstream without
asking for the carry-forward comparison it required for diesel; that
comparison was run anyway because the two methods were already being
computed side by side for the report, and the result is one-sided enough to
flag rather than bury. Plausible reason: maize prices carry a strong trend
(2023-24 inflation and fuel-subsidy removal put current levels far above a
year-ago level), so "52 weeks ago" is a stale anchor exactly where the panel
has moved the most, while carry-forward at least starts from the current
level. **Implemented as specified (seasonal-naive) regardless**, since the
task fixed the method rather than asking for validation, but this is a
material caveat on `forecast_drivers`: its upstream input is measurably
worse than the simplest possible alternative, so any shortfall in
`forecast_drivers` versus `conditional_exog` should be checked against this
before being read as "driver forecasting doesn't help" -- some of the gap
may be an avoidably bad upstream method rather than a ceiling on
forecastability itself.

**Verified before training.** Feature counts and names checked:
`forecast_drivers` produces 18 flat features named `forecast_*` (not
`realised_*`); smoke run trains end to end, 11,011 parameters.

**Cost.** Two full runs (RNN, GRU, `forecast_drivers`, full grid) to
complete the four-row headline table (operational / forecast_drivers /
conditional_exog / foreknowledge) that the source task asks for; not
complete at time of writing this entry.

**Result: the first cut sizes a negative prize.** Both runs complete.
Challenger MAE, NGN/kg, full grid:

| h | RNN operational | RNN forecast_drivers | RNN conditional_exog | RNN foreknowledge |
|---|---|---|---|---|
| 4 | 17.78 | 18.13 | 18.68 | 14.65 |
| 13 | 34.49 | 37.14 | 40.93 | 25.52 |
| 26 | 50.63 | 63.93 | 67.13 | 37.95 |

| h | GRU operational | GRU forecast_drivers | GRU conditional_exog | GRU foreknowledge |
|---|---|---|---|---|
| 4 | 17.64 | 18.71 | 18.65 | 14.57 |
| 13 | 34.24 | 38.01 | 40.49 | 25.27 |
| 26 | 53.69 | 65.29 | 60.83 | 38.25 |

`forecast_drivers` is worse than `operational` at every horizon, both
architectures. The gap between rows one and two -- what better driver
forecasts were supposed to buy in practice -- is negative: -0.35 to -13.30
NGN/kg depending on horizon and architecture. The gap between rows two and
four -- what remains on the table -- is therefore larger than the gap
between rows one and four (operational to foreknowledge), because the
first-cut driver forecasts actively subtract value rather than recovering
part of the foreknowledge gain. `forecast_drivers` beats `conditional_exog`
for RNN at every horizon but is mixed against it for GRU (better at h=13,
worse at h=4 and h=26).

**Why, most likely: the mandated upstream method (D-25 above).** Upstream
seasonal-naive was already shown to lose to plain carry-forward by 2-3x
(60.7 vs 20.1 NGN/kg at h=4). `forecast_drivers` is built exactly as
specified, seasonal-naive included, so a materially worse upstream forecast
than the simplest alternative is baked into the one run that was supposed
to size the prize. This does not mean the prize is genuinely negative; it
means this first cut cannot distinguish "driver forecasting doesn't help"
from "this specific first-cut method, using a mandated component already
shown to underperform carry-forward, doesn't help." Re-running
`forecast_drivers` with carry-forward substituted for upstream (a one-line
change, `realised_upstream`-style branch already exists in `build_flat`) is
the natural next check before concluding anything about the underlying
prize -- not done here because the task specified seasonal-naive rather
than asking for this validation the way it did for diesel.

**Each driver forecast's own accuracy, from `src/driver_forecasts.py`**
(against realised, pooled across the scored grid): diesel RW+drift MAE
22.8/47.2/77.5 at h=4/13/26 (beats carry-forward, D-25 above); rainfall
climatology 4.3-5.0 (beats carry-forward by 2-8x); NDVI climatology
0.018-0.019 (beats carry-forward by 3-13x); upstream seasonal-naive
60.7-80.4 (loses to carry-forward by 2-3x, the outlier). Three of four
driver forecasts are genuinely informative; the run result is nonetheless
negative, consistent with the fourth (mandated, not chosen) component being
weak enough to dominate the outcome.

**Consequence for the "commission the multi-week version" decision.** As
measured, this first cut argues against committing further multi-week work
to rainfall/fuel/neighbouring-price forecasting models on the strength of
this result alone -- but the result is confounded by one mandated,
already-known-weak component. The task's own purpose for the first cut
("sizes the prize... before anyone commits") is only partly served: it
correctly identifies that naive driver-forecast substitution is not a free
win, but it cannot yet separate "the prize is small or negative" from "the
upstream method needs fixing first." Recommend the one-line carry-forward
substitution as a cheap follow-up before treating this as the final answer
on whether to commission further driver-forecasting work.

---

## D-26. Grid consistency completed: GRU unconditional rerun with D-17, operational vs safeguard-removed compared in full

**Decision.** `GRU_unconditional` (build2) reran with the D-17 origin-date
fix already in the code (it had been sitting on the pre-fix 1,592-pair
grid since D-17 landed after its original run). All four "operational"
(build2 unconditional) and "safeguard-removed" (build3 unconditional) runs
-- RNN and GRU, both settings -- are now on the same 1,590-pair grid.
`RNN_conditional` and `GRU_conditional` (build2, foreknowledge) remain on
the pre-fix 1,592-pair grid; left as is, since foreknowledge is not the
current priority and re-running them was explicitly out of scope for this
pass.

**Full comparison, MAE and MAPE, all four runs, same grid:**

| h | RNN operational | RNN safeguard-removed | GRU operational | GRU safeguard-removed |
|---|---|---|---|---|
| 4 (MAE) | 17.78 | 16.91 | 17.66 | 16.47 |
| 13 (MAE) | 34.49 | 31.71 | 34.28 | 30.88 |
| 26 (MAE) | 50.63 | 49.07 | 53.74 | 48.74 |
| 4 (MAPE) | 9.65 | 9.45 | 9.78 | 9.27 |
| 13 (MAPE) | 18.01 | 17.57 | 18.15 | 16.96 |
| 26 (MAPE) | 24.85 | 26.42 | 25.81 | 25.11 |

**Safeguard-removed vs operational, same architecture (MAE delta, negative
is an improvement):** RNN -0.87/-2.78/-1.57 at h=4/13/26; GRU
-1.19/-3.40/-5.00. Both architectures improve at every horizon under
safeguard-removed settings on this panel, GRU by a larger margin at h=26.
Matches D-23's finding, now confirmed on the grid-consistent data.

**GRU vs RNN, same setting (MAE delta, negative is GRU better):**
operational -0.12/-0.22/+3.11 (GRU better at h=4/13, RNN better at h=26 by
3.11 NGN/kg); safeguard-removed -0.44/-0.83/-0.33 (GRU better at every
horizon, though by less than one NGN/kg at h=4 and h=26). No architecture
dominates cleanly; GRU has a slight, mostly small edge, except operational
h=26 where RNN is meaningfully ahead. MAPE tells a mixed story too:
RNN safeguard-removed has the highest h=26 MAPE (26.42%) despite a lower
MAE than GRU operational (53.74) at that horizon, since MAPE and MAE do not
always rank the same way (CLAUDE.md's own caution, restated by
`error_analysis.py`'s README: MAPE weights the low-price years more).

Full table: `outputs/taskA_operational_vs_safeguard_removed_comparison.csv`.

**Not pushed.** Per instruction, none of this session's commits are pushed
to GitHub until reviewed.

---

## D-27. Prioritizing 2 of the deployable candidates going forward: both Build 3 architectures

**Decision.** Applied the same scoring rigor used for the AFEX workstream
to this project's own deployable candidates. Result, unlike AFEX, is
unanimous rather than weight-dependent: **GRU build3 (unconditional)**
first, **RNN build3 (unconditional)** second, both by a clear margin
under every weighting scheme tried. Build 2's two architectures rank
third and fourth, also unanimously.

**Scope of the comparison, and why conditional/conditional_exog/
forecast_drivers are not in it.** This is a governed evaluation, not an
open exploration like AFEX, so the arms left out of the scoring are not
being discarded, only excluded from "which to prioritize for further
refinement" on grounds already established elsewhere in this log:

- **Conditional (foreknowledge)** is never a deployment candidate by
  definition -- CLAUDE.md's own hard rule: "Never present a conditional
  figure as achievable accuracy." It remains governance-required
  regardless (CLAUDE.md: "Read change_control.json from the conditional
  runs... only the conditional arm is comparable to the incumbent"), so
  its outputs stay exactly as they are; it is simply not a candidate for
  "which model goes forward."
- **Conditional_exog** shares the same non-deployability problem
  (forecast-window driver values, just missing the upstream one) and is
  additionally shown worse than unconditional at every horizon for both
  architectures, both builds (D-22, D-23) -- doubly excluded.
- **Forecast_drivers** is deployable in principle but was a clean
  negative at every horizon, both architectures (D-25), traced to one
  mandated, weaker-than-carry-forward component (the upstream seasonal-
  naive method) rather than the general approach. Excluded from this
  round on the same "mechanistically explained failure" basis AFEX
  applied to sorghum, not because the underlying idea is dead.

That leaves the unconditional family: build2 (operational) and build3
(safeguard-removed / capacity-raised) unconditional, both architectures
-- four candidates, the same shape of comparison AFEX ran.

**Scoring.** Weighted composite: vs-incumbent MAE (`vs_panel_fe_pct`,
60% -- the metric this whole evaluation exists to answer, more directly
relevant here than vs-naive since there is a real incumbent to beat),
directional margin against the panel's own always-up/down base rate
(25%, D-19/D-29-style, refreshed to include build3 -- not previously
computed for it), and cross-horizon consistency (15%, std of
`vs_panel_fe_pct` across h=4/13/26). All three min-max normalised across
the four candidates.

| Rank | Candidate | vs-incumbent score | Direction score | Consistency score | Composite |
|---|---|---|---|---|---|
| 1 | GRU build3 (safeguard-removed) | 100.0 | 100.0 | 60.5 | **94.1** |
| 2 | RNN build3 (safeguard-removed) | 80.4 | 65.9 | 80.0 | **76.7** |
| 3 | RNN build2 (operational) | 22.1 | 11.6 | 100.0 | 31.1 |
| 4 | GRU build2 (operational) | 0.0 | 0.0 | 0.0 | 0.0 |

**Unlike AFEX, this ranking does not flip under any tested weighting**
(vs-incumbent-only, equal-thirds, consistency-weighted, direction-
weighted all pick GRU build3 first, RNN build3 second). Build 3 beats
Build 2 on every axis, both architectures, which is the strongest form
of evidence this workstream has produced for a "go forward" pick.

**The headline number this does not change: nothing here beats the
incumbent by the 5% gate threshold, and only one cell beats it at all.**
`GRU build3` at h=4 is the single positive `vs_panel_fe_pct` across all
twelve candidate/horizon rows (+1.90%), still short of the 5% change-
control threshold and still a `change_control` FAIL. Every other
candidate at every other horizon loses to the incumbent, several by a
wide margin (h=26 losses of 36-50%). "Prioritize going forward" means
these two are the strongest base to keep refining, not that either is
ready to recommend for deployment.

**Consequence.** Recommend GRU build3 and RNN build3 (unconditional) as
the two architectures to carry forward for further development on the
main FEWSNET/NADIH evaluation. Build 2's two runs, and the conditional/
conditional_exog/forecast_drivers arms across both builds, are retained
in full -- none of this is a pruning exercise the way the AFEX cleanup
was; the governance record needs all of it, and D-16's own precedent
(discontinue further runs, retain existing outputs as evidence) is the
model being followed here, not deletion.

**Cost.** None to compute (scoring only); `directional_benchmark.py`
rerun to bring build3 into the directional comparison for the first time
(D-19 predates build3's existence).

---

## D-28. Ensembling build2 with build3 does not help; build3 alone stays best

**Decision/finding.** `src/ensemble_build2_build3.py` averaged build2 and
build3's already-trained predictions (same architecture, same grid) --
free, no retraining. Result: the ensemble is worse than build3 alone in
every one of six cells (both architectures, all three horizons). Build2 is
uniformly worse than build3 on `vs_panel_fe_pct` (D-27), so blending the
two doesn't cancel independent errors, it just dilutes build3's better fit
toward build2's worse one. Ensembling only helps when the errors being
combined are meaningfully uncorrelated; here they share the same data,
architecture, and lookback, differing only in regularisation strength, so
the errors move together more than they diverge.

**Consequence.** No further work on this specific ensemble. Confirms
build3 alone, not a blend, is the right base for the two prioritized
architectures (D-27 stands unchanged). Cost: near zero, worth trying
before spending real compute on architecture changes.

---

## D-29. Bracketing build3's capacity choice: hidden=96/192 and a second layer

**Decision.** `RecurrentForecaster` gains `num_layers` (default 1, backward
compatible with every existing config). Three new configs, each changing
exactly one thing versus build3.yaml: `build3_hidden96.yaml` (width down),
`build3_hidden192.yaml` (width up), `build3_2layer.yaml` (depth instead of
width, hidden held at 128). `forward()`'s `h[-1]` already takes the top
layer's final state regardless of layer count, so no other code changed.

**Why.** Build2 (hidden=64) to build3 (hidden=128) was one jump, never
bracketed on either side, and every build in this project has used exactly
one recurrent layer. This checks two different questions with one small
code addition: was 128 the right amount of width, and does adding depth
(a second stacked layer) behave differently from adding width.

**Verified before training.** `num_layers=2` smoke run: 69,763 parameters,
consistent with roughly doubling the recurrent layer's weight matrix; runs
end to end with no other code path affected.

**Cost.** Six full runs (RNN + GRU x three configs), queued in background.
Results in a following entry once complete.

---

## D-30. Capacity bracket complete: width beats depth, GRU still has room at 192

**Decision/finding.** All six new runs complete (D-29). Full comparison,
MAE and `vs_panel_fe_pct`:

| Run | h=4 MAE | h=13 MAE | h=26 MAE | h=4 vs-fe | h=13 vs-fe | h=26 vs-fe |
|---|---|---|---|---|---|---|
| GRU hidden=96 | 16.46 | 31.09 | 50.14 | +1.96 | -6.86 | -40.20 |
| GRU hidden=128 (baseline) | 16.47 | 30.88 | 48.74 | +1.90 | -6.12 | -36.29 |
| GRU hidden=192 | **16.55** | **30.22** | **48.14** | +1.41 | **-3.85** | **-34.63** |
| GRU 2-layer (128) | 16.90 | 31.03 | 49.56 | -0.65 | -6.65 | -38.59 |
| RNN hidden=96 | 16.89 | 31.54 | 49.04 | -0.62 | -8.41 | -37.13 |
| RNN hidden=128 (baseline) | 16.91 | 31.71 | 49.07 | -0.73 | -8.98 | -37.21 |
| RNN hidden=192 | 16.94 | 31.64 | **48.39** | -0.87 | -8.75 | **-35.32** |
| RNN 2-layer (128) | 16.93 | 31.54 | 48.94 | -0.82 | -8.38 | -36.85 |

**GRU's result is the clean one: MAE improves monotonically with width at
h=13 and h=26** (31.09 -> 30.88 -> 30.22; 50.14 -> 48.74 -> 48.14 across
96 -> 128 -> 192), and `vs_panel_fe_pct` improves the same way at both
horizons (-6.86 -> -6.12 -> -3.85; -40.20 -> -36.29 -> -34.63). No ceiling
found yet at 192 -- capacity may still be the binding constraint for GRU
specifically, more than build3's own choice of 128 assumed. h=4 moves the
other way (96 and 128 both beat 192 there), a real trade-off, not noise
in one direction only.

**RNN is messier but not contradictory.** h=4 and h=13 barely move across
96/128/192 (all within about 0.2 NGN/kg of each other -- plausibly seed
noise, not a real capacity effect at this horizon for this architecture).
h=26 shows the same direction as GRU: hidden=192 clearly best (48.39 vs
~49.05 for both 96 and 128), a genuine, if smaller, capacity-helps signal
at the longest horizon.

**Depth loses to width for both architectures, decisively for GRU.** The
2-layer variant (same 128 hidden units as build3's baseline, stacked
instead of widened) is worse than the 1-layer baseline at every horizon
for GRU, and is the only capacity variant that loses to the incumbent at
h=4 (-0.65%, versus +1.90% and +1.41% for the two 1-layer widths). For
RNN, 2-layer roughly ties the 1-layer baseline rather than beating or
badly trailing it. Stacking a second recurrent layer is not a substitute
for a wider single layer on this data, at this scale.

**Consequence.** `hidden=192` (1 layer) is now a stronger candidate than
build3's original `hidden=128` for GRU specifically, and worth adopting
or extending further (`hidden=256`?) as a follow-up, given no plateau was
found yet. Not being adopted as a new "final" recommendation in this
entry without checking seed variance first (D-20's own caution: several
of the margins here, especially at h=4, are the same order of magnitude
as this project's typical per-seed MAE spread) -- that check is the
natural next step before revising D-27's pick.

**Cost.** Six full runs, all complete.

---

## D-31. Continuing the width search: hidden=256

**Decision.** `configs/build3_hidden256.yaml`, extending D-29/D-30's
bracket one step further since no plateau was found at 192. Smoke-verified:
276,099 parameters (up from 192's ~158K), runs end to end.

**Plan.** Run both architectures; if the h=13/h=26 improvement continues,
try a further step (384?); if it plateaus or reverses, that is the
realistic stopping point for width alone on this panel, and stop there
rather than searching indefinitely.

**Cost.** Two full runs, launched next.

---

## D-32. hidden=256 still improving, no plateau at any horizon

**Decision/finding.** Both hidden=256 runs (D-31) complete. Full comparison
against the hidden=192 rows from D-30:

| Run | h=4 MAE | h=13 MAE | h=26 MAE | h=4 vs-fe | h=13 vs-fe | h=26 vs-fe |
|---|---|---|---|---|---|---|
| GRU hidden=192 | 16.55 | 30.22 | 48.14 | +1.41 | -3.85 | -34.63 |
| GRU hidden=256 | 16.33 | 30.13 | 47.91 | +2.77 | -3.55 | -33.97 |
| RNN hidden=192 | 16.94 | 31.64 | 48.39 | -0.87 | -8.75 | -35.32 |
| RNN hidden=256 | 16.20 | 30.83 | 46.53 | +3.53 | -5.94 | -30.13 |

Both architectures improve at every horizon, not just h=13/h=26. GRU's
move is smaller and consistent with the 96->128->192 trend continuing.
RNN's move is larger than anything seen in the bracket so far: h=4 flips
from negative vs-fe at 192 (-0.87%) to clearly positive at 256 (+3.53%),
and h=26 vs-fe closes by 5.2 points (-35.32 -> -30.13), more than it moved
across the entire 96/128/192 bracket in D-30. No plateau or reversal at
either architecture or any horizon.

**Consequence.** Per D-31's plan, this does not stop the search. Params:
276,099 (GRU) / 138,883 (RNN) at 256, both comfortably under the ~5,708
max training rows seen at the final cut, so overfitting-by-parameter-count
is not an obvious concern yet on its own, though this has not been
seed-variance-checked (D-20's standing caution still applies, and applies
more now that the moves are bigger, not smaller). `configs/build3_hidden384.yaml`
created, same single-variable-change pattern as every prior step in this
bracket. Two full runs queued next.

**Note.** The RNN hidden=256 launch failed twice before succeeding, for
tooling reasons unrelated to the model: the background shell had no
`python` on `PATH` (plain `python not found`, exit code 1 on the first
attempt; `source .venv/bin/activate` did not fix it on the second,
suggesting the activation script's PATH change did not propagate to that
shell). Fixed by invoking `.venv/bin/python` directly. Caught before any
run was trusted -- both failed attempts show up as an immediate one-line
error in their output logs, not a completed result, so nothing here was
close to being silently accepted as a real hidden=256 RNN number.

**Cost.** Two full runs, all complete. Two more (384) launched next.

---

## D-33. hidden=384 reverses for both architectures: 256 is the realistic stopping point

**Decision/finding.** Both hidden=384 runs complete. Full comparison
against hidden=256 (D-32):

| Run | h=4 MAE | h=13 MAE | h=26 MAE |
|---|---|---|---|
| GRU hidden=256 | 16.33 | 30.13 | 47.91 |
| GRU hidden=384 | 16.79 | 30.53 | 47.93 |
| RNN hidden=256 | 16.20 | 30.83 | 46.53 |
| RNN hidden=384 | 16.98 | 32.85 | 52.13 |

Both architectures get worse at 384, at every horizon. RNN's reversal is
severe and unambiguous (h=26 alone worsens by 5.6 NGN/kg, more than the
entire 96->256 improvement it had shown up to that point). GRU's is
milder -- h=4 and h=13 clearly worse, h=26 essentially flat (47.91 ->
47.93, a 0.02 NGN/kg move that is almost certainly noise) -- but it is
not a continuation of the 96->128->192->256 trend by any reading.

**Per D-31's own stated stopping rule** ("if it plateaus or reverses,
that is the realistic stopping point for width alone on this panel, and
stop there rather than searching indefinitely"): this is that point.
Hidden=256 is where the width search stops, for both architectures. 384
is not being extended to a further step; there is no signal here that
would justify one.

**What this is and is not.** This settles "how far does widening help,"
not "should build3's production hidden size change from 128 to 256."
D-20's standing caution still applies and has still not been checked at
this scale: every comparison in D-29 through this entry is a single fit
per configuration, and the moves between adjacent widths (especially
128->192->256) are not yet known to be larger than this project's own
seed-to-seed spread. Before recommending hidden=256 as a new production
default, the same seven-seed variance check D-20 ran for build3 at
hidden=128 needs to be run at hidden=256, for both architectures. That
is the natural next step if this is worth taking further; it has not
been done yet, and build3.yaml's hidden=128 default is unchanged.

**Cost.** Two full runs, all complete. No further width runs queued.

---

## D-34. Seed-variance check on hidden=256: real for RNN, not distinguishable from noise for GRU

**Decision/finding.** D-20's own caution, finally applied at this scale.
Both hidden=128 (build3 default) and hidden=256 were fit with the same
seven seeds (0-6), so each seed can be paired across the two configs --
a stronger test than comparing independent spreads, because it removes
whatever that seed's random init/order contributed to both runs and
isolates what changed because of `hidden` alone. Paired MAE difference
(128 minus 256; positive means 256 is better) per seed, one-sample t-test
against zero, df=6:

| Run | h | mean diff | sd | t | significant? |
|---|---|---|---|---|---|
| GRU | 4 | -0.01 | 0.37 | -0.08 | no |
| GRU | 13 | +0.21 | 1.44 | +0.38 | no |
| GRU | 26 | -0.19 | 1.43 | -0.36 | no |
| RNN | 4 | +0.81 | 0.62 | **+3.44** | **yes (p<.05)** |
| RNN | 13 | +0.65 | 1.06 | +1.63 | no |
| RNN | 26 | +2.52 | 2.13 | **+3.14** | **yes (p<.05)** |

**GRU's apparent width improvement (D-29 through D-33) does not survive
this test at any horizon.** The per-seed differences are small and flip
sign about as often as not (e.g. h=26: -1.63, -1.69, +2.51 among others),
consistent with noise, not a real effect of widening from 128 to 256.
The clean, monotonic-looking curve reported across D-29/D-30/D-32/D-33
was real at the level of the seed-median aggregate number, but that
single aggregate number was never itself checked against how much it
moves for reasons unrelated to hidden size -- this is that check, and it
does not hold up for GRU.

**RNN's improvement at h=4 and h=26 is real by the same test** -- both
comfortably clear significance, and the direction is consistent within
each seed's own pair (6 of 7 seeds favour 256 at h=4, 6 of 7 at h=26).
h=13 does not reach significance (t=1.63, needs ~1.94).

**This creates a genuine conflict with a design principle stated in
CLAUDE.md's own project layout**: "`--kind RNN|GRU` selects the recurrent
cell and nothing else, so an RNN-versus-GRU difference is attributable
to gating alone." That guarantee depends on both architectures sharing
one `hidden` value in `build3.yaml`. Adopting hidden=256 for RNN only
would break it; adopting it for GRU too would mean shipping a change for
GRU that this same test says is not distinguishable from seed noise.
Neither option is taken here. `build3.yaml`'s `hidden=128` default is
left unchanged for both architectures pending a decision on which matters
more: architecture-parity in the shared comparison, or RNN's own
strongest available result on its own terms.

**Consequence.** No config change, no promotion to production, nothing
pushed as a result of this entry. This is a documentation-only commit.

**Cost.** None to compute; reused `seed_variance.csv` already on disk
from the D-31/D-33 runs.

---

## D-35. Two safeguards re-run against build3: per-market seed stability, and intervals

**Decision.** `src/seed_analysis.py` and `src/intervals.py` were last run
against build2 only (D-20, D-24), before D-27 made build3 the recommended
candidate. Neither had been rerun since. Both rerun now, scoped to the
FEWSNET output tree only (`outputs/*afex*` excluded via a filtered
`--outdir`, since that tree shares this project's gitignored `outputs/`
directory with the AFEX branch's runs and its files don't carry the same
`convention` column). `outputs/seed_analysis.csv`, `seed_count_curve.csv`,
`intervals_summary.csv`, `intervals_by_regime.csv` and
`intervals_by_market.csv` are now the build3-inclusive versions.

**Finding 1: build3's aggregate margin over naive clears seed noise
everywhere, unlike build2's.** All six build3 unconditional cells
(GRU/RNN x h=4/13/26) now have `margin_over_naive_over_seed_sd` between
1.88 and 11.34 -- comfortably above the 1.0 bar D-20 flagged build2 for
failing at h=4 (GRU 0.88, RNN 0.63). Build3's aggregate result is not a
seed-noise artefact at any horizon, for either architecture.

**Finding 2: per-market verdict stability is not uniformly better, and
RNN h=4 is worse than build2 was.** Markets where the beats-naive verdict
flips depending on which single seed is used, of 15:

| Run | h=4 | h=13 | h=26 |
|---|---|---|---|
| GRU build3 unconditional | 5 | 0 | 2 |
| RNN build3 unconditional | **12** | 1 | 4 |
| GRU build2 unconditional (D-20, for reference) | 9 | -- | -- |
| RNN build2 unconditional (D-20, for reference) | 10 | -- | -- |

GRU improved (9->5 of 15 flipping at h=4). RNN got worse (10->12): at
h=4, 12 of RNN build3's 15 markets have a beats-naive call that depends
on which of the seven fitted seeds you happen to look at. h=13 and h=26
are stable for both architectures (0-4 of 15). Any per-market claim drawn
from build3's h=4 unconditional results is not defensible as reported,
same conclusion D-20 reached for build2, now confirmed current for the
actual recommended build.

**Finding 3: build3's prediction intervals exist now, and 2023-24
undercoverage is real but smaller than build2's was.** At alpha=0.20 (80%
nominal), 2023-24 (fully out-of-sample by construction, 0% calibration):

| Run | h | n | coverage | gap vs 80% nominal | mean width |
|---|---|---|---|---|---|
| GRU unconditional | 4 | 255 | 72.5% | -7.5pp | 103 NGN/kg |
| GRU unconditional | 13 | 287 | 78.7% | -1.3pp | 220 NGN/kg |
| GRU unconditional | 26 | 333 | 74.8% | -5.2pp | 287 NGN/kg |
| RNN unconditional | 4 | 255 | 69.4% | **-10.6pp** | 105 NGN/kg |
| RNN unconditional | 13 | 287 | 77.4% | -2.6pp | 224 NGN/kg |
| RNN unconditional | 26 | 333 | 77.8% | -2.2pp | 310 NGN/kg |

D-24's build2 numbers for the same regime were worse at every comparable
cell: GRU h=26 60.06% (20-point gap), h=13 67.94% (12-point gap), RNN h=4
64.71% (15-point gap). Build3's worst gap (RNN h=4, -10.6pp) is smaller
than build2's best-case gap in that regime. The 2023-24 shock still
breaks calibration for the unconditional arm -- this is not claimed to be
fixed -- but it breaks it less than it used to, consistent with build3's
higher capacity giving it more room to track a regime it cannot see
coming.

**What this does and does not settle before expert review.** Build3 now
has both safeguards current rather than stale. It is not a clean pass:
RNN's h=4 per-market instability is real and worse than build2's, and no
regime here reaches nominal coverage. Both are being handed to reviewers
as known, current limitations, not smoothed into the headline numbers.

**Cost.** Two script reruns, no new training. `outputs/` is gitignored;
only this entry is a tracked-file change.

---

## D-36. Owner instruction: drop the incumbent, naive is the only benchmark

**Decision.** Owner instruction, 2026-09-16: this workstream no longer compares
GRU/RNN build3 against `panel_fe` (the panel fixed-effects incumbent). Panel FE is
its own workstream, managed internally by the owner. The naive (do-nothing)
forecast is the sole benchmark for this project going forward -- for headline
reporting, for any pass/fail judgment, and for how results are framed in
conversation and in documents produced from here on.

**Why this reverses a founding premise of the project, not a small tweak.**
Everything from `CLAUDE.md`'s original framing ("a challenger evaluation for a
production forecasting model") through `change_control.json`'s 5%-vs-incumbent
gate through D-27's own scoring of which candidate to prioritize ("vs-incumbent MAE
... 60%, the metric this whole evaluation exists to answer") was built around
beating panel_fe. That framing is retired as of this entry. It is not being erased
from the record -- every prior decision that reasoned about the incumbent was a
correct description of the evaluation as it was designed at the time, and stays as
written (D-16's own precedent: retain superseded work, do not rewrite it).

**What prompted it, stated plainly.** Reviewing today's fresh Diebold-Mariano
checks (this session, same day): build3 GRU/RNN are statistically indistinguishable
from panel_fe at h=4 and h=13 (p=.40-.80), and significantly *worse* than panel_fe
at h=26 (p<.001, both architectures) -- while both architectures show a real,
DM-confirmed edge over naive at h=4 and h=13. The owner's read: with the incumbent
already covered by its own internally-managed workstream, holding this project's
models to a bar they are not shown to clear (and are shown to lose on at h=26) is
not the useful comparison; whether they beat doing nothing is.

**What actually changes.**
- `CLAUDE.md`'s "What this is", the "recompute the incumbent" hard rule, the
  `change_control.json` rule, the units/conventions line on `vs_panel_fe_pct`, the
  "things that will bite" panel-FE item, the "when something looks too good"
  checklist, and the `src/metrics.py` layout line are all updated to reflect this.
  `RUNBOOK.md`, `docs/METHODOLOGY.md`, `docs/CONDITIONAL_CONVENTION.md` and
  `docs/DATA_AUDIT.md` each get a short banner note pointing here, without
  rewriting their substantive (and still factually accurate) content.
- Nothing is deleted from the codebase. `metrics.paired_table` still recomputes
  `panel_fe` on the same pairs (D-01/D-04's grid-integrity guarantee is a data
  question, not a reporting one, and stays); `change_control()` still exists and
  still runs; `vs_panel_fe_pct` still lands in every `paired_metrics.csv`. Removing
  working, harmless code because a reporting decision changed would be a second,
  unrelated decision, and was not asked for. This entry governs what gets
  *reported and judged*, not what the pipeline is capable of computing.
- Every historical decision entry (D-01 through D-35) that discusses the
  incumbent is left exactly as written. They are accurate history of an evaluation
  that was, at the time, designed around beating panel_fe.

**Consequence for reading anything from D-37 onward.** Any figure phrased as "beats
naive by X%" is this workstream's live comparison. Any figure that would have been
phrased as "beats/loses to panel_fe by X%" should not appear as a headline claim
going forward; if panel_fe numbers are computed for some other internal reason (the
owner's separate workstream may still need them), they are not this project's
result.

**Cost.** None to compute; a documentation and framing change only.

---

## D-37. RNN's real hidden=256 gain, and whether GRU-128 already makes RNN redundant

**Decision/finding.** Two questions asked before deciding whether to give up
RNN's confirmed hidden=256 gain (D-34) to protect architecture parity: how
big is that gain, and does GRU-128 already beat RNN-128 on both accuracy
and direction, which would make the whole question moot.

**How big is RNN's 128->256 gain (D-34 already confirmed it is real at
h=4 and h=26):**

| h | MAE 128 | MAE 256 | improvement | vs-naive 128 | vs-naive 256 |
|---|---|---|---|---|---|
| 4 | 16.91 | 16.20 | 0.72 NGN/kg (4.2%) | +5.9% | +9.9% (+4.0pp) |
| 13 | 31.71 | 30.83 | 0.88 NGN/kg (2.8%) | +17.2% | +19.5% (+2.3pp) |
| 26 | 49.07 | 46.53 | 2.53 NGN/kg (5.2%) | +13.7% | +18.1% (+4.5pp) |

Not huge in absolute terms, but real at h=4 and h=26 (D-34's t-test), and a
meaningful jump in vs-naive terms at those two horizons.

**Does GRU-128 already beat RNN-128 on both accuracy and direction --
tested properly this time, not by the old composite score (D-27), which
answers a different question (which to prioritize overall) than "is GRU
simply better."**

*Accuracy, head-to-head DM test on the actual production forecasts:*

| h | GRU MAE | RNN MAE | dm p | verdict |
|---|---|---|---|---|
| 4 | 16.47 | 16.91 | **.014** | **GRU significantly better** |
| 13 | 30.88 | 31.71 | .159 | tied, not significant |
| 26 | 48.74 | 49.07 | .832 | tied, not significant |

*Direction, McNemar's test on paired correct/incorrect calls (the right
test for two models scored on the identical set of forecasts, not DM
which is for continuous errors):*

| h | GRU correct | RNN correct | McNemar chi2 | verdict |
|---|---|---|---|---|
| 4 | 52.1% | 51.8% | 0.11 | tied |
| 13 | 60.0% | 59.0% | 1.24 | tied |
| 26 | 54.1% | 53.7% | 0.15 | tied |

**GRU does not "beat both" across the board.** It has one real, confirmed
edge: 1-month accuracy. Everywhere else -- 3-month accuracy, 6-month
accuracy, and direction at all three horizons -- the two architectures are
statistically indistinguishable, not GRU-wins. The premise that GRU-128
already makes RNN redundant is not supported by this test; RNN is
carrying real, distinct capability (rough parity on 2 of 3 accuracy
horizons and all of direction, plus its own confirmed capacity headroom)
rather than being a strictly dominated architecture.

**Consequence.** This does not resolve D-34's parity question -- it
answers a different, narrower one (is dropping RNN a free simplification)
with "no, not on this evidence." The choice between protecting parity and
giving RNN its own hidden=256 variant is still open and still the owner's
call.

**Cost.** None to compute; reused predictions_paired.csv already on disk.

---

## D-38. RNN hidden=256 not adopted; build3.yaml stays at hidden=128 for both architectures

**Decision.** Owner decision, 2026-09-16: RNN's hidden=256 result (D-34)
is not adopted. `build3.yaml`'s `hidden: 128` default is unchanged for
both GRU and RNN. This closes the parity-vs-performance question D-34
raised.

**Why, on the evidence.** D-37 tested the actual question that mattered:
does RNN-256 clearly beat the current GRU-128 pick, independent of the
parity principle. It does not. Head-to-head against GRU-128: accuracy
favours RNN-256 numerically at all three horizons but clears significance
at none of them (p=.16/.94/.16); direction is tied at h=4 and h=26 but
**GRU-128 significantly beats RNN-256 at h=13** (60.0% vs 56.7% correct,
McNemar chi2=14.45) -- widening RNN to 256 cost real 3-month directional
accuracy, the horizon this project's own naive-benchmark work (D-24, the
pre-D-36 significance testing) had already flagged as the one place a
result reliably held up. RNN-256 was never a confirmed win being declined
for a procedural reason; it was a mixed result, unconfirmed on the
dimension it improved and confirmed worse on the dimension that mattered
most, once actually tested against the model already in production.

**Consequence.** Both FEWSNET architectures stay at hidden=128, sharing
one `build3.yaml`, preserving the "same everything but the recurrent
cell" guarantee this project's design depends on. `configs/build3_hidden96/
192/256/384.yaml` and `build3_2layer.yaml` remain on disk as documented,
tested, not-adopted alternatives (D-16's retain-don't-delete precedent),
available to revisit if a future change to the data or protocol changes
the calculus.

**Cost.** None; a documentation-only decision.

---

## D-39. Two engineering hygiene fixes from the deployment-readiness audit

**Decision.** First two items of the ML Test Score gap-bridging workplan,
mirrored from `afex-multicommodity`'s D-58 since `requirements.txt` and
`train_one` were byte-identical between branches before this change.

1. **`requirements.txt` pinned to exact versions** (was `>=` ranges):
   torch==2.8.0, numpy==2.0.2, pandas==2.3.3, pyarrow==21.0.0,
   pyyaml==6.0.3, openpyxl==3.1.5. `RUNBOOK.md` documents how to
   intentionally bump a pin (smoke-verify before and after).

2. **`train_one` (`src/model.py`) now fails loudly on a non-finite loss**
   instead of continuing silently. Verified: a normal smoke run
   (`build3.yaml`, GRU) completes unaffected; the detection logic itself
   was verified directly on the AFEX branch (injected NaN input correctly
   raised `RuntimeError`) before being mirrored here, since `train_one`
   is identical code in both places. `run_label` is a new optional
   parameter (default `""`); no existing call site needed to change.

**Cost.** Under ten minutes; a direct mirror of an already-verified fix.

---

## D-40. Test suite mirrored from afex-multicommodity's D-60, plus the same latent bug fixed here too

**Decision.** `tests/` (`conftest.py`, `test_data.py`, `test_model.py`)
and `requirements-dev.txt` copied from `afex-multicommodity`. The suite
is written to be portable across both branches: macro-channel-specific
tests (`TestSequenceChannelNames`, `test_use_macro_*`) detect via
`inspect.signature`/`try: import` whether this branch's `data.py` has
that feature and skip cleanly if not; `num_layers`-specific tests in
`test_model.py` do the same check in the other direction. Result here:
23 passed, 4 skipped (the macro tests, correctly, since that feature is
afex-multicommodity-only); the complementary picture to that branch's 25
passed, 2 skipped.

**The same latent `build_sequence` bug existed here too, since this
branch's version of the function predates today's AFEX-only changes and
has the identical `slice(i - lookback + 1, i + 1)` logic.** Fixed with
the same explicit bounds check, before copying the tests over (so the
copied `test_insufficient_history_returns_not_ok` would actually pass
rather than just being skipped or expected to fail). Confirmed with a
smoke run of `build3.yaml`, GRU: identical numbers (6.86/28.51/48.60 MAE)
to the smoke run in D-39. Same as the AFEX side, this path is never
reached by any real FEWSNET grid, so nothing behind any decision in this
log was ever affected by it.

**Cost.** About 20 minutes: copy, one source fix, one smoke-test
re-verification, full suite passing.

---

## D-41. Integration test and CI mirrored from afex-multicommodity's D-61

**Decision.** `tests/test_smoke.py` and `.github/workflows/tests.yml`
copied unchanged (the fixture and subprocess call are branch-agnostic --
`src/run.py`'s only difference between branches is the pre-existing
`num_layers` config read, which this test's minimal config doesn't
exercise). `requirements-dev.txt` gains `pytest-timeout`.

**Full suite here: 24 passed, 4 skipped** (the macro-channel tests,
correctly, since that feature is afex-multicommodity-only) -- the
complementary picture to that branch's 26 passed, 2 skipped.

**Cost.** About five minutes; a direct, unmodified mirror.

---

## D-42. Equity slice: no evidence the model favours producing over consumption markets, or vice versa

**Decision.** The audit flagged that nobody had asked, of a food-security
tool, whether accuracy is systematically worse for one class of market.
The panel already carries `market_kind` (11 consumption, 5 producing
markets); checked directly against GRU build3, unconditional.

**vs-naive advantage by group, and whether the gap between groups is
itself significant** (Welch's t-test on the per-forecast advantage,
producing minus consumption):

| h | producing vs-naive | consumption vs-naive | group-difference significant? |
|---|---|---|---|
| 4 | +11.3% (DM p=.008) | +6.8% (DM p=.024) | no (t=+1.33) |
| 13 | +21.8% (DM p=.024) | +18.2% (DM p=.005) | no (t=+0.98) |
| 26 | +12.6% (DM p=.340) | +15.1% (DM p=.200) | no (t=-0.52) |

**No group clears the bar at every horizon consistently, and no
horizon shows a significant gap between the two groups.** Both classes
of market do about equally well or badly at the same horizons; there is
no evidence in this test that the model systematically shortchanges
consumption markets (generally poorer, more numerous) in favour of
producing ones, or the reverse. This is a "run and disclose" finding, not
a fix -- reported as found, no action follows from it.

**Cost.** About 15 minutes.

---

## D-43. Model persistence: workplan item 9, the real prerequisite for everything serving-related

**Decision.** Confirmed before starting: no `torch.save` existed anywhere
in this codebase. Every model ever trained behind every entry in this log
was discarded the moment its evaluation script finished. Nothing about
serving, a canary process, or rollback (the audit's Infrastructure tests
#4/#6/#7) was possible until this existed.

**`save_checkpoint`/`load_checkpoint` added to `src/model.py`**: bundles
a model's `state_dict`, its `Scaler`'s fitted numpy state (mean/sd for
sequence channels, flat features, and targets -- a saved model is
useless without the exact scaling it was trained under), and metadata
(kind, hidden, channel/flat counts, market list, `num_layers`) into one
`torch.save`'d file. `load_checkpoint` returns the raw pieces; the caller
reconstructs the actual `RecurrentForecaster`/`Scaler` objects, so
loading never silently depends on those classes' current implementation
matching what produced the file.

**Wired into `src/run.py` behind `--save-latest-cut-models`, off by
default.** When set, only the most recent retrain cut's seven seed
checkpoints are kept (the previous cut's directory is deleted before the
new one is written), so a full 35-cut run doesn't accumulate hundreds of
checkpoints by default -- this answers 2.1's own storage caveat directly
rather than leaving it as an open question.

**Verified three ways, in increasing order of realism.** (1) A synthetic
unit test (`tests/test_model.py::TestCheckpointRoundTrip`): train a tiny
network, save it, reload it, assert the reloaded model's predictions are
bit-for-bit identical to the original's. (2) A real smoke run of
`build3.yaml` GRU *without* the new flag: identical numbers
(6.86/28.51/48.60 MAE) to every prior smoke run today, confirming zero
default-behaviour change. (3) The same smoke run *with* the flag: exactly
one `models/cut_<date>/` directory exists afterward (the last of the
three smoke cuts, not all three), and the reloaded checkpoint's metadata
and parameter count (72,579, matching `hidden=128`) are exactly right.

**Not yet done, and explicitly out of scope for this entry**: `run_afex.py`
does not have this wired in yet (same pattern, not applied); the
"which saved model counts as *the* current one" convention (workplan
2.2) and the serving-cadence decision (3.1) are still open and are what
this unlocks, not what it resolves.

**Cost.** About an hour: the save/load functions, the run.py wiring, one
new unit test, three real verifications.

---

## D-63. Process error, and the finding it surfaced: D-47's directional result does not replicate

**Decision.** Launching more seeds for RNN operational's h=13 directional
result (the workplan's own next step after D-47) was run with
`--seeds 0 1 ... 11` but **no `--out` override**, so it wrote to the
default path and overwrote `outputs/afex_operational/RNN/` -- the
original 7-seed production output -- instead of writing alongside it.
This breaks D-16's own retained-evidence precedent, which had otherwise
been followed carefully everywhere else today (D-45's superseded-output
handling, D-50's correction, D-56's ablation). No entry already written
in this log depends on the raw file surviving, but the exact 7-seed
`forecasts.csv`/`predictions_paired.csv` D-47 was computed from no
longer exists, and since these AFEX runs use `--device mps` -- which
this project's own `RUNBOOK.md` already documents as not bit-reproducible
run to run, unlike `cpu` -- rerunning seeds 0-6 does not reliably recover
the original numbers. Flagged plainly rather than smoothed over.

**What the new 12-seed run actually shows, and it is the most important
finding to come out of today's AFEX work.** Recomputing D-47's exact
seed-count-curve method on the new data:

| k (seeds) | mean direction hit-rate | % of subsets beating both baselines |
|---|---|---|
| 1 | 47.6% | 0.0% |
| 6 | 49.7% | 0.1% |
| 12 (all) | 49.7% | 0.0% |

**This does not replicate D-47's finding at all.** D-47 found a smooth,
monotonic climb from 52.8% (k=1) to 61.0% (k=7, all seeds), read as
noise cancelling out to reveal a real signal. The new, larger sample
shows no such climb -- it sits flat around 48-50% (a coin flip) at every
seed-count, and the fraction of subsets beating both naive baselines
never exceeds 2.7% at any k, against D-47's 100% at k=7. Checked directly:
seeds 0-6 *in this new file* (the same seed numbers D-47 used) give a
median direction hit-rate of 47.4%, not 61.0% -- confirming this is not
just "different seeds happened to land differently," the same seed
numbers produced a materially different result on MPS this time.

**Consequence for D-39's selection.** RNN operational was picked as the
"direction pick" specifically on the strength of D-47's h=13 result. That
result does not hold up under a larger, independent seed sample. Of the
two things this AFEX exploration had going for it after today's full
rigor pass (D-49's GRU full-exog DM significance, and D-47's RNN
directional signal), **only one survives**: GRU full-exog's h=13 edge
over naive (D-49) is unaffected by any of this, since it is a
Diebold-Mariano test on the actual historical forecast record, not a
seed-retraining question, and its underlying file was never touched
today. RNN operational's own selection rationale is now unconfirmed,
not merely "not yet firmed up" as D-47 concluded.

**What this does not do.** It does not prove RNN operational is worse
than GRU full-exog at direction, or that no real signal exists -- only
that the specific evidence claimed for one did not survive a proper
retest. No config change is made here; this is a finding, and D-39's
standing selection is now flagged as resting on weaker ground for its
RNN half than previously believed.

**Process fix going forward.** Any future exploratory run that is not
meant to become the new production artifact gets an explicit `--out`
override to a clearly-named side directory, full stop, regardless of how
routine the run seems.

**Cost.** One seven-seed production artifact is gone and not
recoverable; the replacement finding is more informative than what was
lost.

---

## D-44. Monitoring workplan items 10-12: data invariants, a regression-warning tool, training-cost tracking

**Decision.** Three small, independent additions, each opt-in or
additive, each verified to leave every existing behaviour unchanged.

1. **`validate_panel(panel)`** (`src/data.py`), called at the end of
   `load_panel`: no duplicate market names, no market with zero observed
   prices at any date, no non-positive price where a value is present
   (a real gap is `NaN`, never `<=0`; a `<=0` value means an upstream
   data or unit bug). The pre-existing weekly-spacing check stays where
   it was, on the raw dates before the `Panel` is built. Verified against
   the real panel (`data/panel_weekly.parquet` loads and validates
   cleanly) and four new unit tests.

2. **`src/check_regression.py`**: flags a `(build, model, convention, h)`
   whose MAE moved by more than a threshold (default 10%) since its
   previous run. This required a real design fix mid-build: the first
   draft compared the two most recent `paired_metrics.csv` files on disk,
   but each run *overwrites* its own file at a fixed path, so there is
   never more than one snapshot per config to compare against -- caught
   before shipping it, not after. Fixed with an actual history:
   `append_run_history` (same file) appends one row per horizon to
   `outputs/run_history.csv` at the end of every real (non-smoke)
   `run.py` invocation, and `check_regression.py` reads that log. A
   warning tool, not a gate -- it never fails the run it's called from.
   Six new unit tests.

3. **Training wall-clock time recorded**: `run_metadata.json` gains
   `wall_seconds`; every real (non-smoke) run also appends a row
   (timestamp, build, kind, hidden, params, device, wall_seconds) to
   `outputs/training_time_log.csv`, so a future slowdown is visible as a
   trend rather than only felt anecdotally.

**Verified**: a smoke run of `build3.yaml` GRU produces identical MAE
numbers to every prior smoke run today (6.86/28.51/48.60), correctly
does *not* write to `run_history.csv` or `training_time_log.csv` (both
are non-smoke-only by design), and does report `wall_seconds` in its own
metadata. Full suite: 35 passed, 4 skipped.

**Cost.** About 90 minutes, including the mid-build redesign of
`check_regression.py`.

---

## D-45. Workplan 5.1: a real pass/fail bar for the post-D-36 world

**Decision.** D-36 retired `change_control()`'s 5%-vs-incumbent gate for
this workstream without replacing it with anything -- there was no
answer to "how would we know a future result is good enough to act on,"
only "how would we know if it beats naive at all." `src/quality_gate.py`
answers that, as a standalone post-hoc tool in the same family as
`intervals.py`/`seed_analysis.py`, not a change to `run.py`'s live loop:

**A horizon passes only if both:**
1. Diebold-Mariano p<0.05 vs naive (already computed into every run's
   `diebold_mariano.csv`) -- is this specific deployed forecast's
   historical track record distinguishable from chance.
2. `margin_over_naive_over_seed_sd` > 1 (D-20/D-34's own bar, reusing
   `seed_analysis.analyse_run_horizon` rather than reimplementing it) --
   would a re-trained model likely reproduce this margin.

**Why both, not either.** Today's own work found real cases where a
result passes one and fails the other -- D-46's GRU full-exog (passed
seed-variance, initially miscomputed as failing DM until D-50's
correction) and D-49 (passed DM, seed-variance found separately in D-50)
being the clearest example. Requiring both is deliberately the more
conservative reading of a result, not the more convenient one.

**Verified against the actual current models**: `python
src/quality_gate.py --run-dir outputs/build3_underfit_corrected/
GRU_unconditional --gate-horizons 4 13` reports PASS at both gate
horizons (dm_p=.001/.0005, seed ratios 5.84/10.36), matching every DM
and seed-variance number already on record from today's work exactly.
RNN build3 also PASSes both. Three new unit tests, including one that
required fixing a genuine bug in the *test fixture itself* before it
would pass: independently noisy predictions from several seeds beat a
single naive guess through ensembling's own variance reduction even with
zero true architectural edge, so a fair "this model has no real skill"
fixture has to track naive's own guess, not just be noisy around the
truth at naive's noise level -- getting this fixture right was itself a
small, concrete demonstration of the exact ensembling-reduces-noise
effect this project's own `seed_aggregation: median` setting (D-11)
relies on.

**Cost.** About an hour, including debugging the test fixture. `main`
mirror queued next.

---

## D-46. A cheap GRU+RNN ensemble trial: not a confirmed win, not a loss either

**Decision.** D-28 found ensembling build2+build3 doesn't help. Different
question, not yet asked: does a plain 50/50 average of the two *current*
build3 architectures (GRU, RNN) do any better than either alone. No new
training -- reuses `predictions_paired.csv` already on disk for both.

| h | GRU MAE | RNN MAE | 50/50 ensemble MAE | naive MAE |
|---|---|---|---|---|
| 4 | 16.47 | 16.91 | 16.49 | 17.97 |
| 13 | 30.88 | 31.71 | 30.79 | 38.30 |
| 26 | 48.74 | 49.07 | **47.88** | 56.83 |

**DM test, ensemble vs. each architecture and vs. naive:**

| h | vs GRU | vs RNN | vs naive |
|---|---|---|---|
| 4 | p=.81 (tied) | p=.78 (tied) | **p=.001 (real)** |
| 13 | p=.78 (tied) | p=.78 (tied) | **p=.0005 (real)** |
| 26 | p=.33 (tied) | (not separately tested, same direction) | p=.115 (not quite) |

**Reading it straight.** The ensemble is never significantly better than
either architecture alone -- it is not a confirmed improvement. But it is
never worse either, and it is numerically the best of the three at h=26
(47.88, beating both GRU's 48.74 and RNN's 49.07 by more than either beats
the other). This is a mild, plausible-but-unconfirmed candidate, not a
result on the strength of D-28's own bar. Not adopted; noted as a cheap,
low-risk option if simplicity of a single architecture is not a
requirement.

**Cost.** None to compute; reused existing files.

---

## D-47. Four remaining workplan decisions, made and documented rather than left open

**Decision.** The audit's four decision-gated items (2.2, 3.1, 5.1's
sibling questions 3.3/3.4), resolved now that the engineering
prerequisites (D-43's persistence, D-45's gate) exist to act on them.

**2.2, which saved model counts as "current":** the most recent retrain
cut's artifact, not a separately-promoted one. This project already
retrains on a fixed cadence (13 weeks) rather than on-demand; adding a
separate promotion step would be process overhead this team's size and
cadence doesn't need yet. Convention: `outputs/<build>/<kind>_<convention>/
models/` (D-43) always holds exactly the latest cut by construction
(older cuts are deleted as each new one is saved), so "current" is simply
"whatever's there" -- no separate pointer file needed, the directory
already only ever contains one answer.

**3.1, what "serving" means:** a weekly batch job, not an on-demand
service. Matches the actual data cadence (weekly prices, 13-week
retrains) and needs no uptime/latency engineering a request-driven
service would. `src/predict.py` (new) implements this: load the current
checkpoint, load the latest available data, produce one batch of
h=4/13/26 forecasts, write them to a dated file, refuse to run on stale
input rather than silently forecasting from it.

**3.3, canary convention:** `predict.py` always writes the current
model's forecasts alongside the immediately-previous cut's, for at least
one full retrain cycle, so a newly promoted model is never trusted alone
before there is something to compare it against.

**3.4, rollback convention -- corrected while writing RUNBOOK.md, not
left as first drafted.** The first draft of this entry claimed rollback
was free because "D-43 already keeps checkpoints on disk." That is not
what D-43 actually built: it deletes the *previous* cut's checkpoints
before saving each new one, specifically to avoid disk bloat, which
means there is no history on disk to roll back to by design. Caught
before committing rather than after. The honest convention, written into
`RUNBOOK.md`: rolling back means either re-running training up to the
desired earlier cut (real compute cost, since nothing was kept), or
manually copying a checkpoint elsewhere before the next save would
overwrite it, a step someone has to remember to take, not one this code
does automatically. This is a real, acknowledged gap between "avoid
accumulating hundreds of checkpoints" and "support instant rollback" --
both are reasonable goals and this entry does not pretend they were
reconciled for free.

**Cost.** Four decisions plus `src/predict.py`, described in the next
entry.

---

## D-48. `src/predict.py` built and verified against a real checkpoint

**Decision.** The actual inference path (D-47's 3.1/3.2/3.3), built and
tested against a real (smoke-scale) checkpoint before being trusted, not
just the synthetic unit fixtures. Loads the one checkpoint D-43's save
convention keeps, the same panel path the training run used, reuses
`build_sequence`/`build_flat`/`Scaler` unchanged (train/serve skew is
not possible by construction, not by a separate check), and writes one
forecast per scored market per horizon from the panel's most recent
available week.

**Three real behaviours verified directly, not assumed:**
1. **Basic prediction**: ran against a real smoke checkpoint, produced
   48 rows (16 markets x 3 horizons) with plausible price levels and the
   correct origin date (the panel's actual last date, 2024-09-18, not
   today's date -- confirms it is forecasting *from* the data's edge, not
   confusing "when this script runs" with "what the data supports").
2. **Staleness gate**: with a realistic 2-week limit, correctly refused
   with exit code 1 and a clear message (the real panel is 104 weeks
   stale relative to today, so this is the actually-correct behaviour
   right now, not a hypothetical).
3. **Canary comparison**: with a synthetic prior prediction file placed
   in the same directory, correctly found and merged it, printing both
   forecasts side by side.

**Cost.** About 90 minutes including the rollback-claim correction
above. Closes the workplan's Phase 3 to the extent it can be closed
without a live serving environment to deploy into, which does not exist
and was never in scope for today.

---

## D-49. Lookback window bracket; owner adopts 26 weeks for both architectures

**Decision/finding.** Lookback (52 weeks since inception, never swept)
bracketed at 26 and 104 weeks on `build3.yaml`, both architectures.
Smoke-tested first per RUNBOOK discipline. lookback=104 rejected as an
invalid comparison: its grid shrinks from n=1590 to n=1543 (a smaller,
later-starting slice of the panel, not the same pairs under a different
model) -- the same class of error D-01 named, applied here to window
length instead of grid regeneration. Point estimates at lookback=104
were also worse for both architectures at every horizon regardless; not
pursued further.

**lookback=26 vs. 52 is a valid, grid-matched comparison (n=1590 both
sides) and was seed-paired the same way as every capacity decision this
project makes:**

| | RNN h=4 | RNN h=13 | RNN h=26 | GRU h=4 | GRU h=13 | GRU h=26 |
|---|---|---|---|---|---|---|
| mean diff (52 minus 26) | 0.306 | 0.011 | 0.080 | 0.181 | 0.234 | **1.339** |
| t | 1.68 | 0.03 | 0.09 | 1.01 | 0.88 | **2.88** |
| significant? | no | no | no | no | no | **yes (5%)** |

GRU shows one real result: h=26 MAE is significantly lower with
lookback=26 (25.11% to 24.85% MAPE); h=4/h=13 unaffected. RNN shows no
significant effect anywhere, but critically, every single point estimate
also favours 26 over 52 -- there is no horizon, for either architecture,
where the direction points against this change. Checked specifically
because "not significant" is not the same as "no effect either way," and
the direction matters before extending a change validated on one
architecture to both.

**Owner decision, 2026-09-23: adopt lookback=26 for both RNN and GRU in
`build3.yaml`,** not GRU alone. `configs/build3.yaml`'s `lookback`
changed from 52 to 26. This is a deliberate departure from how the
equivalent AFEX decision (D-66) was made: AFEX's RNN operational and GRU
full-exog are already separate, independently-tuned builds by D-39's own
design, so changing one alone preserved nothing. FEWSNET's build3.yaml is
a single shared config specifically so that any RNN-vs-GRU difference is
attributable to the recurrent cell alone (D-38's explicit "same
everything but the recurrent cell" guarantee) -- forking a GRU-only
lookback would have broken that guarantee for a change that has no
confirmed downside for RNN either. `outputs/build3_underfit_corrected/
{RNN,GRU}_unconditional/` now hold the lookback=26 runs; the superseded
lookback=52 runs are retained, not deleted, at `..._lookback52_superseded/`
(D-16 precedent).

**Not yet updated as a result of this change.** `outputs/
fewsnet_final_scoring_candidates.csv`, `outputs/capacity_bracket_comparison.csv`
and the other historical aggregate/summary tables still reflect the
lookback=52 numbers for build3 and have not been regenerated. Anyone
pulling from those files rather than from `build3_underfit_corrected`'s
live output directories will see stale figures until they are refreshed.

**Cost.** No new compute for the decision itself; the bracket runs
(4 full 7-seed runs) were already complete from an earlier pass. File
swap and config edit only.

---

## D-50. Diebold-Mariano bug fixed: the overlap correction was blending unrelated markets together

**Decision/finding.** `diebold_mariano()`'s Newey-West overlap correction
assumes one chronologically-ordered series -- it exists specifically
because h-step forecasts from nearby origins share target weeks and are
therefore correlated. `run.py` built its paired table via
`groupby(["origin", "market", "h"])`, and because `origin` sorts first,
consecutive rows interleaved all 15 markets at each date before moving
to the next date. Every lag term the correction computed was therefore
comparing different markets on nearby dates, not the same market's own
forecasts over time -- not the correlation the test is designed to
capture, discovered while building a worked example for an unrelated
explanation.

**Fix.** `diebold_mariano()` gains an optional `groups` parameter
(`src/metrics.py`). When given, the HAC correction is computed
separately within each group's own chronological order (one market's
own time series, uncontaminated by any other market) and the results
combined assuming independence across groups, rather than one pooled,
boundary-crossing series. Omitting `groups` leaves existing behaviour
byte-identical, confirmed directly (a synthetic single-series check
before and after the change gave the same stat and p to full precision).
`run.py` now sorts each horizon's table by `(market, origin)` before the
DM call and passes `market` as `groups`.

**Every DM p-value for the current build3 (lookback=26, D-49) moved in
the same direction: more significant, sometimes decisively.**

| h | RNN (before -> after) | GRU (before -> after) |
|---|---|---|
| 4 | p=.0029 -> p=.00006 | p=.0002 -> p=.000004 |
| 13 | p=.0012 -> p=.000006 | p=.0004 -> p=.000002 |
| 26 | **p=.154 -> p=.0066** | **p=.079 -> p=.0010** |

**Both six-month margins are now confirmed.** This is the headline
change: every document produced this session, including the status
refresh sent for review, describes six months as "a real margin, not
yet statistically confirmed." That description is now out of date. All
three horizons -- one, three and six months -- clear significance for
both architectures under the corrected test. `quality_gate.py` reads
`diebold_mariano.csv` directly rather than recomputing DM itself, so it
picks up the fix automatically on next read; it was not re-run
separately since its own horizons (4, 13) were already confirmed either
way.

**What this does not change.** The gate horizons (4, 13) were already
confirmed before this fix and remain so -- nothing here rescues a weak
result, it corrects an artificially conservative one. The per-market
six-month check (only 1 of 15 markets for RNN, 3 of 15 for GRU beat
naive individually, reported in the status refresh) is unaffected by
this fix and still stands: a confirmed *pooled* margin is compatible
with most individual markets not sharing in it, for the same reason a
blended average can look better than the parts underneath it, discussed
at length earlier this session regarding other people's published
figures. Six months being pooled-significant is not the same claim as
six months working market by market.

**Not yet done.** The seasonal-naive-v2 comparison run earlier today
(RNN not significant anywhere, GRU borderline at 1 and 3 months) used
the old, unfixed function. Re-running it with the corrected version is
the natural next step and was flagged as likely to move in the same
favourable direction, based on every other comparison checked today.

**Cost.** About 30 minutes: the fix, a backward-compatibility check, and
regenerating both architectures' `diebold_mariano.csv` from already-
existing `predictions_paired.csv` files (no retraining).

---

## D-51. Seasonal-naive v2 re-checked with the fixed DM test: GRU now confirmed at every horizon

**Decision/finding.** D-50's "not yet done" item, closed. The
seasonal-naive-v2 benchmark (deflated seasonal index applied
multiplicatively to the origin price, built earlier today) re-tested
against both architectures using the corrected, panel-blocked DM test
rather than the pre-D-50 pooled one.

| h | RNN (before D-50 fix -> after) | GRU (before D-50 fix -> after) |
|---|---|---|
| 4 | p=.513 -> p=.353, still not significant | p=.052 -> **p=.018, now confirmed** |
| 13 | p=.210 -> **p=.047, now confirmed** | p=.056 -> **p=.004, now confirmed** |
| 26 | p=.250 -> p=.065, close but not significant | p=.107 -> **p=.012, now confirmed** |

Every cell moved favourably, matching the pattern already seen against
naive and panel_fe in D-50 -- confirming this wasn't a one-off, the
DM fix systematically understated significance across every comparison
run on this panel, not only the ones already checked.

**This changes the honest answer to "how impressive is this" given
earlier today, materially.** GRU beats a benchmark that already knows
the harvest calendar, with confirmed significance, at all three
horizons -- not "beats naive," a substantially higher bar. RNN clears it
only at three months, sits just short at six months, and does not clear
it at one month (margin there is 1.2%, likely too small to ever
resolve). The margin-shrinkage explanation given earlier today (smaller
true effect against a smarter benchmark) still explains why the numbers
are smaller than the plain-naive comparison; it does not mean the result
is now weak -- GRU's edge over a genuinely well-informed baseline is
real and proven, not merely plausible.

**Cost.** No new compute; re-scored existing predictions against the
already-built seasonal-naive-v2 series with the already-fixed test
function.

---

## D-52. A proper second benchmark: seasonal naive, built from a deflated seasonal index, with an honest by-period breakdown

**Decision/finding.** The Medel review (case 7 of the external-source
comparison work) recommends at least two benchmarks, not one; this
project has only ever reported against plain carry-forward naive. Built
and tested a seasonal-naive benchmark instead of leaving this a stated
gap.

**First attempt, ruled out and logged rather than quietly discarded.**
A naive using the actual price from 52 weeks before the target date
("same time last year") was built first. It is dramatically worse than
plain carry-forward at every horizon (MAPE 31.9%/32.5%/33.1% against
carry-forward's 9.6%/18.6%/23.6%). Cause, confirmed rather than assumed:
Nigerian maize carries a real but small harvest-cycle swing (roughly
±15 percentage points around the yearly average, see the seasonal index
below) alongside a much larger year-over-year inflation/currency-
devaluation trend over this period. Reaching back a full year in raw
naira imports a year of inflation as noise; the modest seasonal signal
is swamped by it. Margins against this version looked spectacular
(40-73%, p near zero) and were **not adopted or reported as a result** --
reporting a huge margin over a benchmark this easy to beat would be the
exact mistake this project's own review of external sources (South
Africa's missing baseline, Vesper's unbenchmarked claims) has spent
effort calling out in other people's work.

**Second attempt: the seasonal index, deflated, applied multiplicatively
to a recent price instead of reaching back a year in raw terms.** Food
CPI built by compounding `data/external/inflation.xlsx`'s monthly food
inflation (MoM) into an index; nominal price deflated by it; index
computed as `100 * geometric_mean_across_years(deflated_month_avg /
deflated_year_avg)` per calendar month, using only complete (12-month)
years, per the same construction the owner supplied for a different
dataset's methodology doc. Pooled across the 15 scored markets (each
market normalised to its own mean before pooling), 11 complete years
(2013-2023):

| Month | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Index | 94.3 | 95.0 | 95.6 | 99.5 | 99.9 | 105.9 | 110.2 | **112.7** | 107.5 | 95.1 | 93.0 | **91.5** |

Low right after harvest (Nov-Dec), high in the pre-harvest lean season
(Aug) -- a real, sensible agricultural pattern, and narrower than the
same index built without deflating first (88.5-116.6 nominal vs
91.5-112.7 deflated), confirming some of the apparent nominal
"seasonality" was actually inflation timing, not the harvest cycle.

The naive itself: `forecast = origin_price * (SI[target_month] /
SI[origin_month])`. This is a genuinely harder benchmark than plain
carry-forward, not an easier one: 9.6%->9.2%, 18.6%->16.5%,
23.6%->22.5% MAPE.

**Pooled result against both architectures, corrected DM test (D-50):**

| h | RNN margin | RNN p | GRU margin | GRU p |
|---|---|---|---|---|
| 4 | +1.2% | .353 | +3.5% | **.018** |
| 13 | +5.2% | **.047** | +9.1% | **.004** |
| 26 | +8.9% | .065 | +13.0% | **.012** |

**GRU clears this harder bar at all three horizons. RNN clears it only
at three months**, sits just short at six (p=.065), and does not clear
one month (margin there is 1.2%, likely too small to ever resolve).

**Per-market breakdown (all 15 markets, each with its own local
deflated seasonal index rather than the pooled one above -- built the
same way, 11 complete years each, no market needed a fallback).** Beats
the per-market seasonal naive in 8/15 (both architectures) at one month,
10/15 (RNN) and 12/15 (GRU) at three months, and **15/15 for both** at
six months -- a materially more consistent picture than the 1/15 (RNN)
and 3/15 (GRU) markets that individually beat plain carry-forward naive
at six months. Individual-market significance is rare given the small
per-market sample (~100-111 pairs vs ~1,500+ pooled, expected loss of
power, not a red flag): three markets clear p<.05 alone, split both
directions -- GRU wins at Maiduguri (1mo), GRU loses at Gwandu Dodoru
(1mo), RNN loses at Kaura Namoda (1mo).

**The finding that matters most for how this gets described externally:
the pooled win is not a general, all-conditions win.** Broken down by
the same three periods used throughout this project (2015-2019,
2020-2022, 2023-2024), pooled across all markets:

| Period | RNN h=4/13/26 margin | GRU h=4/13/26 margin |
|---|---|---|
| 2015-2019 | **-9.0% / -33.5% / -53.4%, all SIG LOSSES** | **-10.5% / -33.1% / -48.0%, all SIG LOSSES** |
| 2020-2022 | -1.0% / +3.4% / -0.6%, none significant | -1.1% / **+6.2% (SIG)** / +5.6% |
| 2023-2024 | **+3.7% / +18.8% / +33.4%, all SIG WINS** | **+10.0% / +26.8% / +37.0%, all SIG WINS** |

Both architectures lose significantly to the seasonal-adjusted naive at
every horizon in the calm 2015-2019 period, sometimes badly. The pooled,
all-period confirmed win exists because the 2023-2024 shock wins are
large enough to outweigh the calm-period losses when averaged together,
not because the models are generally better than a calendar-aware guess.
Verified this holds against plain carry-forward naive too, specifically
in 2023-2024: both models beat both naive versions at all three
horizons there, all confirmed significant (RNN +5.6% to +37.8%, GRU
+10.0% to +40.7%, depending on horizon and which naive).

**Consequence.** This is the credible second benchmark this project's
own external-source review said was missing. It should travel with the
plain-naive margin everywhere this project's results are described
externally, along with the by-period caveat -- reporting the pooled win
alone would be the same kind of incomplete picture this project has
criticised elsewhere.

**Cost.** About two hours across both seasonal index builds, the ruled-
out year-ago version, the per-market index, and the full period/market
breakdowns.

---

## D-53. Three more naive variants tried; all easier to beat than plain carry-forward, both architectures sweep all of them

**Decision/finding.** Rounding out the naive-benchmark comparison
started in D-52. Three more classical variants built and tested against
both architectures, pooled, corrected DM test (D-50). None turned out
harder than plain carry-forward -- unlike D-52's seasonal naive, these
three are confirmatory, not additional proof of anything stronger.

**Drift naive** (`origin_price * exp(drift * h)`, drift = mean weekly
log-difference over all history strictly before origin, expanding
window -- the exact convention already validated for diesel forecasting
in `src/data.py`'s `_diesel_drift`, applied here to the maize price
series itself instead of diesel). Weaker than carry-forward (MAPE
9.6->9.7%, 18.6->19.4%, 23.6->25.2%): a 12-year expanding drift averages
across too many different price regimes to track current momentum. Both
architectures clear it at all three horizons (RNN +6.8%/+17.0%/+10.6%,
GRU +9.0%/+20.4%/+14.6%, p<=.0022 throughout).

**Moving-average naive** (trailing 4-week mean price at origin). Also
weaker than carry-forward (9.6->11.0%, 18.6->19.0%, 23.6->23.8%): for a
series this close to a random walk, averaging in slightly older prices
adds lag without adding signal. Both architectures clear it at all three
horizons (RNN +20.3%/+19.1%/+15.7%, GRU +22.1%/+22.4%/+19.4%,
p<=.0040 throughout).

**AGRICAF-style naive** ("future price change = mean of past observed
changes" per that paper's own stated definition -- arithmetic level
differences, not the log/geometric drift above; `origin_price + h *
mean_arithmetic_weekly_change`, same expanding-window convention).
Weaker than carry-forward (9.6->9.7%, 18.6->19.0%, 23.6->24.2%), close to
but slightly less aggressive than the log-drift version. Both
architectures clear it at all three horizons (RNN
+6.9%/+16.7%/+11.8%, GRU +9.0%/+20.1%/+15.8%, p<=.0072 throughout).

**Consequence.** Of five benchmarks now tested (plain carry-forward,
seasonal, drift, moving-average, AGRICAF-style), only the seasonal one
(D-52) is genuinely harder to beat than the one already in this
project's headline number, and it is the one place RNN's advantage
mostly does not hold up while GRU's does. The other three sweep cleanly
for both architectures but should not be cited as strengthening the
case beyond what D-52 already establishes, since they are easier bars,
not harder ones.

**Cost.** About 45 minutes for all three, reusing the existing
predictions_paired.csv files and the D-50-fixed test throughout.

---

## D-54. Stale historical aggregate CSVs regenerated (the gap D-49 left open)

**Finding.** D-49 flagged `outputs/fewsnet_final_scoring_candidates.csv` and
`outputs/capacity_bracket_comparison.csv` as not yet updated after the
lookback=26 adoption. Both still carried the lookback=52 build3 numbers.
Neither file has a committed generator script; both were built by hand
from `report.py`'s `headline()` table over a run directory, so
refreshing them means re-running that same computation against the
current `outputs/build3_underfit_corrected/{RNN,GRU}_unconditional/`
(the live lookback=26 runs D-49 already produced), not new training.

**`fewsnet_final_scoring_candidates.csv`.** The two `build3
(safeguard-removed)` rows (RNN, GRU) are replaced with the current
lookback=26 numbers and relabeled `build3 (safeguard-removed,
lookback=26)` so a future reader does not have to guess which lookback
produced them. The four `build2 (operational)` rows are untouched; they
do not depend on `build3.yaml`.

| | RNN h=4 | RNN h=13 | RNN h=26 | GRU h=4 | GRU h=13 | GRU h=26 |
|---|---|---|---|---|---|---|
| MAE, was (lookback=52) | 16.912 | 31.711 | 49.068 | 16.471 | 30.876 | 48.738 |
| MAE, now (lookback=26) | 16.720 | 31.764 | 48.923 | 16.333 | 30.452 | 46.752 |
| vs_naive_pct, was | 5.900 | 17.215 | 13.663 | 8.357 | 19.393 | 14.242 |
| vs_naive_pct, now | 6.968 | 17.075 | 13.917 | 9.121 | 20.501 | 17.737 |

**`capacity_bracket_comparison.csv` -- not a clean refresh.** This table's
purpose is comparing capacity variants (hidden=96/128/192, 2-layer)
against each other. Only the hidden=128 baseline row is current
build3; the hidden=96/192 and 2-layer bracket runs were never rerun at
lookback=26 (`configs/build3_hidden96.yaml`, `build3_hidden192.yaml`,
`build3_2layer.yaml` all still read `lookback: 52`, confirmed by
grep). Overwriting only the baseline row would silently turn this into
a lookback=26-vs-lookback=52 comparison table without saying so, which
is the same class of measuring-stick error this project's rules exist
to catch. Instead: the baseline rows are updated and relabeled
`(lookback=26, baseline)`; every other row is relabeled `(lookback=52,
not re-run at 26)`. The capacity conclusion itself is unaffected --
D-64/D-65-equivalent brackets on this side of the project already found
hidden=128 to be the pick, and nothing here suggests revisiting that at
lookback=26, but the table is now honest about what was and was not
re-run rather than implying a comparison that does not exist.

**Not done.** The `hidden=96/192`/2-layer bracket was not rerun at
lookback=26. If someone wants a real capacity-vs-lookback=26 comparison,
that is new compute (4 full 7-seed runs at lookback=26), not a file
edit, and has not been requested.

**Also flagged, not actioned.** `20260922_NADIH_Maize-RNN-GRU_
Status-and-Open-Decisions_v2.docx`, delivered the day before D-49, cites
build3 numbers from before the lookback change and has not been found on
this machine to check directly. It should be treated as stale until
re-issued; regenerating a delivered document was not requested here so
it was not touched.

**Cost.** No new training; recomputed from existing predictions_paired.csv
files. About 10 minutes.

---

## D-55. True foreknowledge run on current build3: the deployable model does not, and should not, match it

**Finding.** Current build3 (lookback=26, D-49) had never had a true
`conditional` run, only `conditional_exog`, a narrower convention that
withholds the upstream-price channel (see `docs/CONDITIONAL_CONVENTION.md`).
Ran `python src/run.py --config configs/build3.yaml --kind {RNN,GRU}
--convention conditional --device cpu` to fill that gap, all drivers
(diesel, upstream price, rainfall, NDVI) realised in advance rather than
estimated at origin time.

**Result, deployable (unconditional) vs. true foreknowledge (conditional),
same grid, n=1590 per horizon:**

| | RNN h=4 | RNN h=13 | RNN h=26 | GRU h=4 | GRU h=13 | GRU h=26 |
|---|---|---|---|---|---|---|
| MAE, unconditional (deployable) | 16.72 | 31.76 | 48.92 | 16.33 | 30.45 | 46.75 |
| MAE, conditional (foreknowledge) | 14.28 | 24.35 | 34.46 | 14.17 | 23.25 | 34.26 |
| MAPE, unconditional | 9.30% | 17.50% | 26.01% | 9.24% | 17.06% | 24.85% |
| MAPE, conditional | 8.47% | 14.32% | 19.56% | 8.23% | 13.62% | 19.20% |

Foreknowledge wins by a wide, growing margin with horizon (about 15% lower
MAE at h=4, up to 30% lower by h=26), confirmed significant at every
horizon for both architectures with the D-50-fixed, market-blocked DM test
(dm_p effectively 0, dm_stat 6.5-8.8, all favouring the conditional run).

**This is the expected, correct result, not a finding to act on.** Per
`docs/CONDITIONAL_CONVENTION.md` and this file's own hard rule, a
conditional figure assumes perfect foresight of rainfall, diesel and
upstream prices and is never presented as achievable accuracy. The
deployable model losing to it by a wide margin is the model behaving
correctly, since real driver uncertainty is a genuine cost, not a
modelling failure to close. Raised because the question "does our
current model beat the foreknowledge variant" had never actually been
checked on current build3 before today; `conditional_exog`'s numbers
(D-nothing logged; see the earlier session note) had been mistakenly
read as answering it, and they measure a different, narrower thing.

**Not a change-control result either.** `change_control()` reports PASS
for the conditional run against panel_fe at both gate horizons, but
that gate is meaningless here: panel_fe's own convention is unresolved
(`docs/CONDITIONAL_CONVENTION.md`), and comparing a foreknowledge
challenger run to the incumbent proves nothing about deployable
accuracy either way.

**Cost.** About 15 minutes total training (RNN and GRU, current
build3.yaml, 35 retrain cuts, 7 seeds each), plus the DM check.

---

## D-56. `load_grid`/`build_grid_windows` gain an optional `require_horizons`; 57 (market, origin) pairs newly scored at h=4/h=13

**Finding.** The frozen grid (`07_panel_fe_forecasts.parquet`) stops at
origin 2024-03-20 for every market, confirmed by reading the raw file
directly, not inferred: zero rows exist past that date, for any horizon.
That's not `load_grid`'s completeness filter hiding later rows, the file
itself was never built past there, because the last horizon (26 weeks)
needs a real actual that far out, and `panel_weekly.parquet`'s own price
history ends 2024-09-18 (2024-09-18 minus 26 weeks lands exactly on
2024-03-20). h=4 and h=13 already have real actuals for several more
months of origins that the frozen grid simply never uses.

**Fix, additive only.** `load_grid()` and `build_grid_windows()`
(`src/data.py`) both gain an optional `require_horizons` parameter,
defaulting to `None` (= today's behaviour: every horizon in `horizons`
must have a real actual, unchanged for every existing caller). Passing a
subset keeps an origin whose longer horizon has no actual yet instead of
dropping it whole. `run.py` gained a matching `--require-horizons` flag.
One more guard was needed: the row-construction loop in `run.py` was
unconditionally building a scoring row for every horizon regardless of
whether an actual existed, which would have fed `NaN` actuals into
`mae()`/`mape()` (neither skips `NaN`) and poisoned that horizon's MAE
for every OTHER origin too, not just the new ones. Fixed by skipping row
construction when `actual` is `NaN`, itself a no-op under default
behaviour since that case was previously unreachable.

**New grid.** `src/extend_grid_h4h13.py` continues each market's own
28-day origin cadence past its last historical origin, for h=4/h=13
only, using real `panel_weekly.parquet` data already sitting unused
past March 2024. No new data source. 51 new origins across all 15
markets (2024-03-27 through 2024-06-19, market-dependent).

**A second, unplanned effect of the same fix, found while checking n
rather than assumed.** Comparing the new run's rows against the old
run's by exact (market, origin, h) key, not just by date range, surfaced
6 more newly-scored pairs that have nothing to do with 2024: Biu,
Damaturu, Lagos/Mile 12, Maiduguri, Potiskum and Saminaka each had an
origin at 2018-10-24 that the canonical run was dropping **in its
entirety** -- not because its 1- or 3-month data was bad, but because
its *6-month* target lands on 2019-04-24, the panel's known 15-week
outage week (D-02). Confirmed directly against `07_panel_fe_forecasts.
parquet`: all 9 rows D-02 documents as hitting that outage week are
there, 6 of them are h=26 rows from this same origin, with perfectly
real h=4/h=13 targets (2018-11-21, 2019-01-23) sitting right next to
them. D-02's rectangularity rule was discarding those two good horizons
along with the one bad one. `require_horizons=[4,13]` rescues exactly
that: kept at h=4/h=13, correctly still excluded at h=26. The other 3
rows D-02 names (Dandume/Mubi at h=4, Gombe at h=13) hit the outage week
on their *own* required horizon and stay excluded, correctly -- nothing
about D-02 was wrong, only its side effect on unrelated horizons for 6
specific origins.

**Validated before trusting it.** All 4,770 historical prediction rows
compared against the existing `build3_underfit_corrected` run:
max difference ~2e-5 (RNN), ~6e-6 (GRU), floating-point noise. h=26's
own pooled n stayed at exactly 1,590, untouched.

**Raw MAE/MAPE, before vs. after, pooled across all 15 markets:**

| h | | n | MAE | MAPE | vs. naive |
|---|---|---|---|---|---|
| 4 | RNN, before | 1590 | 16.72 | 9.30% | +6.97% |
| 4 | RNN, after | 1647 | 18.50 | 9.34% | +9.68% |
| 4 | GRU, before | 1590 | 16.33 | 9.24% | +9.12% |
| 4 | GRU, after | 1647 | 18.18 | 9.29% | +11.23% |
| 13 | RNN, before | 1590 | 31.76 | 17.50% | +17.07% |
| 13 | RNN, after | 1647 | 33.47 | 17.32% | +24.53% |
| 13 | GRU, before | 1590 | 30.45 | 17.06% | +20.50% |
| 13 | GRU, after | 1647 | 32.90 | 16.98% | +25.80% |
| 26 | both | 1590 | unchanged | unchanged | unchanged |

MAE rises at both horizons (the new pairs carry the higher 2024 price
level), MAPE is flat to slightly better, and the margin over naive
improves by 2-7.5 points at both horizons for both architectures. The
57 new/rescued pairs are a real improvement, not a regression, but 57
against 1,590 is a 3.6% addition; treat the shift as directional, not
as a new headline number on its own.

**The 51 origins that are genuinely new 2024 data, isolated on their
own, pooled, both architectures:**

| h | n | RNN MAE/MAPE | RNN vs. naive | GRU MAE/MAPE | GRU vs. naive |
|---|---|---|---|---|---|
| 4 | 51 | 75.24 / 10.59% | +24.9% (p<.0001) | 76.90 / 10.46% | +23.2% (p<.0001) |
| 13 | 51 | 88.33 / 11.02% | +62.6% (p<.0001) | 111.02 / 13.72% | +53.0% (p<.0001) |

Both architectures win decisively here, but n=51 is about 3% the size of
the canonical 1,590 and sits entirely in the April-June 2024 naira
devaluation window (naive's own MAE there, 100-236, is 4x+ the panel's
typical level) -- consistent with the established shock-period pattern,
not a contradiction of it, but too thin to sit beside the headline
numbers without this caveat attached.

**Not committed to the frozen grid file itself.** `data/
baseline_h4h13_extended.parquet` is a new, separate file; `07_panel_fe_
forecasts.parquet` is untouched, per the standing rule.

**Cost.** About 20 minutes: the code change, the grid script, two full
training runs (~15 min), and the historical-invariance check.

---

## D-57. Two audits: the frozen grid isn't arbitrary, and 2022/2019's losses are the same mechanism as 2015-2019's

**D-01, verified rather than re-trusted.** Rebuilt the exact mistake D-01
describes: one global 28-day sequence from the earliest legitimate
origin (2015-09-16) applied to all 15 markets alike, ignoring that five
markets (Biu, Damaturu, Gombe, Mubi, Potiskum) have no real price data
until a full year later. Result: 1,680 naive candidate pairs, only 210
(13%) match the real grid, 1,391 real pairs would be silently missed or
misdated. The real grid's staggering isn't an arbitrary artifact either:
every market's first real origin lines up exactly with when that
market's own price history actually starts (2015-09-16 through
2016-10-12 across the 15 markets), then proceeds every 28 days from
there. Reading the grid instead of regenerating it remains the right
call, and now for a reason beyond loyalty to the retired incumbent: every
decision this project has logged sits on top of this exact pair set.

**2022 and 2019, same root cause as D-52's 2015-2019 finding, isolated
this time to two specific years.** Both show the identical three-part
signature: naive is unusually sharp that year (2022: 9.60% MAPE, the
best of 2020-2024; 2019: 10.65%, best of 2017-2021), weekly price changes
are unusually mean-reverting (autocorrelation -0.158 in 2022, -0.171 in
2019, the two most negative years in the whole 2016-2021 stretch), and
RNN's direction accuracy collapses below a coin flip (36.8% in 2022,
44.9% in 2019, against 77-93% in the years around them). 2019's damage is
not spread across all twelve months: January, October, November and
December all look normal (60-86% direction accuracy); the collapse is
concentrated March-September, worst in March, April and August (6-8%
direction accuracy). The regime blend (D-54/D-55, `regime-blend-
exploration` branch) softens 2022's loss (RNN: -74.7% raw to -69.6%
blended) but does not fix it, consistent with a soft blend that never
fully commits to seasonal naive even in an unambiguously calm year.

**Cost.** About 30 minutes, all read from existing predictions_paired.csv
files and the raw panel; no new training.

---

## D-58. A tolerance-band accuracy metric by geopolitical zone

**What the metric is.** Owner-specified, externally motivated: a forecast
**passes** if it lands within X% of the actual price, above or below;
otherwise it **fails**. Two versions:
- **Zone-specific bounds:** North West 8%, North East 21%, South West 10%.
- **One national bound:** 12% for every market.

Reported alongside pass rate: **mean deviation** (average |forecast -
actual| / actual across every prediction in the zone, the same quantity
as MAPE; reported because it has no threshold and so compares zones
fairly where pass rate does not), and **average overshoot** (FAIL
predictions only: how many percentage points past the bound they land).

**Zone mapping** (Nigeria's six geopolitical zones; FEWSNET covers three):
- North West: Dandume, Giwa, Saminaka, Kano/Dawanau, Kaura Namoda,
  Gwandu/Dodoru, Gujungu (n=775 per horizon)
- North East: Biu, Maiduguri, Damaturu, Potiskum, Gombe, Mubi (n=594)
- South West: Lagos/Mile 12, Ibadan/Bodija (n=221)

**Source.** `outputs/build3_underfit_corrected/{RNN,GRU}_unconditional/`,
the canonical n=1590 run, unless stated. Not the D-56 extension.

### Zone-specific bounds

| Zone | Bound | 1mo pass (RNN/GRU) | 3mo pass | 6mo pass |
|---|---|---|---|---|
| North West | 8% | 52.5% / 51.6% | 26.5% / 26.7% | 18.1% / 19.5% |
| North East | 21% | 90.9% / 91.8% | 70.0% / 73.1% | 48.5% / 52.4% |
| South West | 10% | 77.4% / 77.8% | 41.2% / 44.3% | 32.1% / 33.0% |

| Zone | 1mo mean dev (RNN/GRU) | 3mo mean dev |
|---|---|---|
| North West | 10.28% / 10.18% | 18.82% / 18.56% |
| North East | 8.75% / 8.64% | 16.63% / 15.86% |
| South West | 7.31% / 7.57% | 15.19% / 15.01% |

Average overshoot of fails, one number per zone:

| Zone | 1mo (RNN/GRU) | 3mo | 6mo |
|---|---|---|---|
| North West | 9.60 / 9.14pp | 16.26 / 15.82pp | 24.49 / 23.72pp |
| North East | 8.39 / 8.85pp | 13.69 / 13.21pp | 18.87 / 18.18pp |
| South West | 10.36 / 10.32pp | 12.78 / 12.71pp | 20.40 / 19.06pp |

Split by direction, both architectures, all three horizons. Each cell
is (number of fails, average overshoot in pp) as RNN / GRU:

| Zone | h | too high (RNN / GRU) | too low (RNN / GRU) |
|---|---|---|---|
| North West | 4 | 154, 12.07 / 169, 11.07 | 214, 7.83 / 206, 7.56 |
| North West | 13 | 250, 17.63 / 254, 17.05 | 320, 15.19 / 314, 14.83 |
| North West | 26 | 248, 32.16 / 248, 30.36 | 387, 19.58 / 376, 19.34 |
| North East | 4 | 31, 11.15 / 33, 10.43 | 23, 4.68 / 16, 5.60 |
| North East | 13 | 82, 18.69 / 73, 18.19 | 96, 9.42 / 87, 9.03 |
| North East | 26 | 135, 28.92 / 132, 26.17 | 171, 10.94 / 151, 11.20 |
| South West | 4 | 19, 12.79 / 20, 11.68 | 31, 8.88 / 29, 9.38 |
| South West | 13 | 45, 14.21 / 46, 13.23 | 85, 12.02 / 77, 12.40 |
| South West | 26 | 51, 26.00 / 52, 23.24 | 99, 17.52 / 96, 16.80 |

### National 12% bound

| Zone | 1mo pass (RNN/GRU) | 3mo pass | 6mo pass |
|---|---|---|---|
| North West | 68.3% / 69.8% | 38.7% / 39.7% | 27.2% / 28.9% |
| North East | 74.9% / 74.6% | 48.3% / 48.5% | 26.1% / 30.0% |
| South West | 81.0% / 81.4% | 47.5% / 50.2% | 33.9% / 37.6% |
| **All** | **72.5% / 73.2%** | **43.5% / 44.5%** | **27.7% / 30.5%** |

| Zone | 1mo overshoot (RNN/GRU) | 3mo | 6mo |
|---|---|---|---|
| North West | 9.41 / 9.56pp | 15.16 / 14.76pp | 23.33 / 22.59pp |
| North East | 8.67 / 8.45pp | 14.78 / 13.59pp | 20.71 / 19.91pp |
| South West | 10.16 / 10.09pp | 12.21 / 12.11pp | 18.94 / 18.36pp |

Split by direction at 12%, cells as (fails, overshoot pp) RNN / GRU:

| Zone | h | too high (RNN / GRU) | too low (RNN / GRU) |
|---|---|---|---|
| North West | 4 | 102, 13.19 / 104, 12.85 | 144, 6.74 / 130, 6.93 |
| North West | 13 | 201, 17.51 / 201, 17.00 | 274, 13.42 / 266, 13.07 |
| North West | 26 | 221, 31.91 / 219, 30.10 | 343, 17.81 / 332, 17.64 |
| North East | 4 | 68, 11.15 / 78, 10.33 | 81, 6.59 / 73, 6.44 |
| North East | 13 | 142, 17.60 / 147, 15.58 | 165, 12.35 / 159, 11.75 |
| North East | 26 | 180, 29.47 / 181, 26.82 | 259, 14.63 / 235, 14.58 |
| South West | 4 | 16, 12.99 / 15, 13.19 | 26, 8.43 / 26, 8.31 |
| South West | 13 | 42, 13.15 / 38, 13.80 | 74, 11.68 / 72, 11.22 |
| South West | 26 | 50, 24.51 / 47, 23.61 | 96, 16.03 / 91, 15.66 |

### Per market, zone-specific bounds, h=4, North West and South West

| Market | Bound | RNN pass | GRU pass |
|---|---|---|---|
| Gwandu, Dodoru | 8% | 60.4% | 56.8% |
| Kaura Namoda | 8% | 59.5% | 60.4% |
| Gujungu | 8% | 56.8% | 55.0% |
| Dandume | 8% | 53.6% | 52.7% |
| Giwa | 8% | 52.3% | 45.9% |
| Kano, Dawanau | 8% | 52.3% | 55.9% |
| **Saminaka** | 8% | **32.7%** | **34.5%** |
| Lagos, Mile 12 | 10% | 80.0% | 80.9% |
| Ibadan, Bodija | 10% | 74.8% | 74.8% |

### Blend and naive, zone-specific bounds, h=4

From `outputs/regime_blend_soft/{RNN,GRU}/` (the main blended
configuration, regime-blend-exploration branch's D-56), which runs on
the **extended** n=1647 grid, not the n=1590 grid above:

| Zone | RNN blend | GRU blend | Naive |
|---|---|---|---|
| North West (n=802) | 53.4% | 53.7% | 52.4% |
| North East (n=616) | 91.7% | 92.2% | 89.1% |
| South West (n=229) | 76.0% | 77.3% | 76.0% |

Blend vs. naive here is a same-pairs comparison. **Blend vs. the raw
model tables above is not**: different grids (1647 vs. 1590 pairs), so
the small blend-over-raw gap should not be quoted without re-scoring the
raw model on the extended grid first. Flagged rather than smoothed; an
earlier chat summary compared them directly and also misquoted the raw
North East figure.

### What to take from it

1. **Pass rate under zone-specific bounds is not a ranking of where the
   model forecasts best.** North East's 91% at 1 month comes largely from
   its 21% bar; its mean deviation (8.75%) is only modestly better than
   North West's (10.28%), while the pass-rate gap is 38 points. Mean
   deviation is the threshold-free comparison.
2. **Saminaka is the single biggest drag on North West**: roughly half
   the pass rate of every other North West market, both architectures,
   on a full n=110. Unexplained here; worth its own look.
3. **Failures that overshoot (forecast too high) miss by more than
   failures that undershoot**, every zone, every horizon, both
   architectures, under both bound schemes. Most pronounced in North
   East (18.7pp vs. 9.4pp at 3 months; 28.9pp vs. 10.9pp at 6 months,
   RNN). Too-low fails outnumber too-high fails in every cell except
   North East at 1 month (both architectures under zone bounds, GRU
   only at 12%), so the model under-calls more often but its
   over-calls are the larger misses.
   The 6-month too-high overshoot (26 to 32pp) is roughly double the
   too-low figure; that asymmetry grows with horizon.
4. **North East fails most narrowly at every horizon** under both bound
   schemes. **North West is worst on both pass rate and overshoot by 6
   months**, the two problems stacking.
5. **Pass rate falls fast with horizon at a fixed bar**: at 12%,
   roughly 73% / 44% / 29% at 1 / 3 / 6 months.
6. AFEX computed the same way on its own branch (afex-multicommodity
   D-73) passes at a lower rate wherever the two are comparable.

**Cost.** About 45 minutes across all tables; read-only, no training.

---

## D-59. Owner decision: GRU is the one FEWSNET model, with a point-in-time soft blend; everything else decommissioned

**Decision (owner, 2026-09-28).** One model per workstream plus its soft
blend; everything else documented and retired. For FEWSNET that is the
GRU on `configs/build3.yaml` (lookback 26, hidden 128, D-49), scored in
`outputs/build3_h4h13_extended/GRU_unconditional/` (D-56 grid) and
`outputs/build3_underfit_corrected/GRU_unconditional/` (canonical
1,590-pair grid). The companion is the soft blend in
`src/regime_blend.py`, now on main. AFEX made the same call on its
branch (afex-multicommodity D-76). Every retired path is listed in
`docs/DECOMMISSIONED_20260928.md`.

**Why GRU over RNN.** Extended grid, same pairs, DM grouped by market:

| h | n | RNN MAE/MAPE | GRU MAE/MAPE | DM p, GRU vs RNN |
|---|---|---|---|---|
| 4 | 1647 | 18.50 / 9.34% | 18.18 / 9.29% | .07 |
| 13 | 1647 | 33.47 / 17.32% | 32.90 / 16.98% | .13 |
| 26 | 1590 | 48.92 / 26.01% | 46.75 / 24.85% | <.001 |

GRU is ahead at every horizon, significantly at h=26. D-38 already found
GRU-128 significantly better than the best RNN (hidden 256) on h=13
direction. RNN-256's MAE edge (D-34) was never re-run at lookback 26 and
is retired with the rest.

**The blend leaked the future, and is now fixed.** The
regime-blend-exploration version (its D-54 to D-56) fitted each market's
seasonal index on every complete year in the panel, including years after
the origin being forecast, and fed that index into the blended forecast.
That breaks the hard rule that no statistic derived from a test window
may reach a fit. The regime-scaling constant `z_scale` was also
full-sample. Both are now point-in-time:
- The index for an origin in year Y uses only complete calendar years
  before Y (at least 3).
- `z_scale` uses only z readings dated before the origin.
- With no index available the blend falls back to the pure GRU: 40
  pairs at h=4/h=13 and 44 at h=26, all 2015 origins in 10 markets.
- A further 63-64 pairs per horizon have no regime reading and also get
  pure GRU weight, as before.
- The point-in-time re-implementation was checked first: with the year
  filter removed it reproduces the old seasonal-naive column exactly
  (max difference 1e-13).

| h | GRU | blend, look-ahead (old) | blend, point-in-time | naive |
|---|---|---|---|---|
| 4 | 18.18 / 9.29% | 18.00 / 8.89% | 18.52 / 9.32% | 20.48 / 9.69% |
| 13 | 32.90 / 16.98% | 33.54 / 15.80% | 34.57 / 16.68% | 44.34 / 18.91% |
| 26 | 46.75 / 24.85% | 46.74 / 22.00% | 47.38 / 22.50% | 56.83 / 23.57% |

**What the corrected blend is and isn't.**
- **Worse than the raw GRU on MAE**, the primary metric, at the gate
  horizons: DM p=.027 (h=4) and p=.002 (h=13). No difference at h=26
  (p=.59). This is why it is the documented companion, not the headline
  forecast.
- **Better on MAPE at h=13 and h=26** (16.68% vs. 16.98%; 22.50% vs.
  24.85%), and still beats naive at every horizon (p<.001).
- **Better on direction at every horizon**: 63.1% vs. 60.9% (h=4), 67.7%
  vs. 62.9% (h=13), 61.5% vs. 57.5% (h=26). McNemar chi2 = 4.8, 32.8 and
  12.3, all above 3.84. Caveat: this pooled McNemar ignores clustering
  by market, so the h=4 result is the least secure.
- **Zone pass rates barely move.** D-58 bounds, h=4, blend vs. GRU:
  North West 53.2% vs. 51.6%, North East 91.7% vs. 91.6%, South West
  77.3% vs. 77.7%; national 12%: 72.3% vs. 72.9%. These replace D-58's
  blend row, which used the look-ahead blend.

**Retired.** Every RNN run, build1 and build2, the hidden-size,
two-layer and lookback brackets, the lookback-52 GRU, the conditional-exog
GRU (lookback 52), the hard-switch blend, the look-ahead soft blend, the
pre-D-56 blend, the FEWSNET/AFEX market extension (its own branch, D-56),
smoke runs and the historical aggregate tables.
- Outputs moved to `outputs/_archive/20260928_decommissioned/`.
- Configs moved with `git mv` to `configs/_archive/`.
- Branches `regime-blend-exploration` and `fewsnet-afex-market-extension`
  tagged `archive/<name>`, not deleted.
- Nothing deleted. `outputs/build3_underfit_corrected/GRU_conditional/`
  stays: it is the only arm comparable to panel FE
  (`docs/CONDITIONAL_CONVENTION.md`). The RNN code path still runs, for
  reproduction.

**What this changes elsewhere.**
- Every soft-blend figure logged before this entry is optimistic: the
  exploration branch's D-54 to D-56, D-58's blend row, and the "best
  configuration" tables given in chat on 2026-09-28.
- `run_all.sh` now defaults to `configs/build3.yaml`, GRU only.

**Cost.** About 40 minutes: point-in-time rewrite, one re-score, archive
moves. No training.

---

## D-60. Raw FEWS NET multi-commodity file screened; rice and gasoline relative prices tried on the GRU, not adopted

**Source.** `FEWS_NET_Staple_Food_Price_Data.xlsx` (owner's Downloads,
received 2026-09-30): 315,712 rows, Nigeria only, 2003-10-29 to
2024-09-18, 30 markets, 30+ product and price-type series.

**What the file is, checked against ours.**
- White maize wholesale, divided by 100 (the file quotes per 100 kg),
  equals `data/panel_weekly.parquet` `price` exactly on every overlapping
  (market, week). Nothing to replace there, and the file has no real
  price for any of our 233 proxy-filled weeks.
- Diesel is a different series from our `diesel` column: correlation
  0.97, but a median absolute difference of 10-15% per row. The raw file
  has readings for 668 of our 2,656 interpolated diesel weeks.
- All 16 of our markets have weekly sorghum, millet, cowpea, rice,
  groundnut, gari, yam, yellow maize, retail maize, gasoline, palm oil
  and bread for 2015-2024. Pre-2012 history covers at most 4 markets.

**Four checks without retraining** (scripts and tables in the session
scratchpad, not committed):
1. *Lead-lag screen.* For each series: how much extra of the next 4- or
   13-week maize log change it explains, beyond maize's own last 4 weeks,
   within market, non-overlapping origins 2015-2024. Two versions per
   series: its own recent change, and its price relative to maize
   (log X/maize minus that market's own past mean of the ratio, so
   point-in-time). Relative prices carry the signal; changes barely do.
   Extra R², 4 / 13 weeks: gasoline 5.1 / 6.1%, rice (5% broken) 4.0 /
   7.6%, our diesel 2.8 / 7.2%, the raw diesel 1.6 / 5.2%, national food
   CPI (control) 1.3 / 2.3%. Sorghum, cowpea and retail maize: about 0.
2. *Fuel and the 2023 shock.* Maize's largest 3-month rise ended
   2023-08 (+84%), the same month as gasoline's (+156%, subsidy
   removal); diesel's ended 2022-05 with no maize response. No fuel
   series led the shock, and the sign of the gasoline-to-maize link flips
   by period (+0.15 in 2015-19, −0.30 in 2020-22, −0.60 in 2023-24).
3. *Independence* (participation ratio, as in AFEX's v3 sheet). At
   13-week changes: white maize alone 1.8 effective series out of 16; all
   wholesale food 5.6 of 189; everything including retail and fuel 9.4 of
   473. Yellow maize and retail maize correlate 0.96 and 0.90 with white
   maize wholesale, so they add almost nothing.
4. *Local deflator for the seasonal index.* Replacing national food CPI
   with a local basket makes point-in-time seasonal naive worse: MAE at
   1 / 3 / 6 months 20.48 / 39.99 / 54.92 with food CPI, 21.22 / 43.13 /
   56.21 with a local food basket, 21.41 / 41.66 / 55.64 with a non-grain
   basket (both worse at 1 and 3 months, p ≤ .001). Local grains share
   maize's harvest cycle, so deflating by them removes the seasonality the
   index exists to capture. Food CPI stays.

**The retrain.** `configs/build3_relprice.yaml` is `build3.yaml` plus
four flat features at the origin: rice (5% broken, wholesale) and
gasoline (retail) relative to maize, as in check 1, plus an availability
mask each. A missing value is masked, never dropped, so the scored pairs
are the flagship's. Built by `src/build_relprice.py` into
`data/external/fews_relprice_weekly.parquet`; rice exists for 15 of 16
markets (none for Gujungu). Code on branch `fewsnet-relprice`. 73,091
parameters (flagship 72,579). Same 1,590 pairs per horizon, identical
actuals:

| h | flagship MAE / MAPE | relprice MAE / MAPE | vs naive | DM p | seed-paired t |
|---|---|---|---|---|---|
| 4 | 16.33 / 9.24% | 16.16 / 9.19% | +9.12% → +10.10% | .31 | −1.56 (5/7 seeds better) |
| 13 | 30.45 / 17.06% | 30.07 / 17.26% | +20.50% → +21.49% | .35 | −1.57 (5/7) |
| 26 | 46.75 / 24.85% | 47.83 / 26.45% | +17.74% → +15.84% | .22 | +0.52 (4/7) |

Better in 2020-24 at every horizon (3-month 2023-24 MAE 65.59 → 62.86),
worse in 2015-19 at every horizon (6-month 33.83 → 37.25). A plausible
reason is that early origins have little history behind the "past mean
of the ratio"; not tested. Markets split at 3 months, from Dandume
(−3.88) to Damaturu (+2.22).

**Decision: not adopted.** Nothing is significant, and 6 months gets
worse. Under D-45 an unconfirmed gain does not replace the flagship.
The screen's in-sample promise mostly did not survive an out-of-sample
retrain; its significance figures also treated markets as independent
when they behave like fewer than two series at 13 weeks (check 3).

**Open, if wanted.** Re-run flagship and relprice at 12 seeds (the 5/7
lean at 1 and 3 months is what D-47 says more seeds would settle); rice
only, since gasoline's sign flips by period; switch the feature on only
after several years of ratio history. `src/predict.py` does not build
these features, so adoption would also need that change.

**Cost.** About 2 hours: screen, one 7-seed retrain (about 25 minutes).

---

## D-61. One GRU per horizon, step 1: clearly worse than one shared model, not adopted

**Question.** Would a separate GRU for each horizon, free to specialise,
beat the flagship's single model with a shared core and a 3-horizon
output?

**What changed.** `src/run.py` gained `--model-horizons` (branch
`fewsnet-per-horizon`): train and score a model for a subset of
horizons while still loading the grid with every protocol horizon, so
the scored pairs are identical to a full run's. Training windows then
only need the chosen horizon's target to exist, so the 1-month model
gets more recent windows per cut (6,007 vs 5,708 at the last cut).
`configs/build3_per_horizon.yaml` is `build3.yaml` with only the build
name changed, so these runs stay out of the flagship's history. Three
7-seed runs, everything else as the flagship (step 1 tests
specialisation alone, no per-horizon tuning).

**Result.** Same 1,590 pairs per horizon:

| h | flagship MAE / MAPE | per-horizon MAE / MAPE | vs naive | DM p | seed-paired t |
|---|---|---|---|---|---|
| 4 | 16.33 / 9.24% | 17.08 / 9.66% | +9.12% → +4.99% | <.001 | +3.63 (0/7 seeds better) |
| 13 | 30.45 / 17.06% | 31.24 / 17.81% | +20.50% → +18.45% | .012 | +1.88 (3/7) |
| 26 | 46.75 / 24.85% | 48.84 / 25.86% | +17.74% → +14.06% | .001 | +1.97 (3/7) |

Direction: 60.2 → 62.0% (1 month), 62.2 → 62.9% (3), 57.5 → 55.5% (6,
McNemar χ² = 4.04, marginal). The 3-month forecast falls outside the 1-
and 6-month forecasts for 45.8% of (market, origin) pairs, against
37.9% for the flagship.

**What it shows.**
- The 6-month model trained on exactly the flagship's windows and is
  still 2.09 NGN/kg worse. The only thing removed is learning the 1- and
  3-month targets alongside it, so the shorter targets were helping the
  long one.
- The 1-month model had more and more recent data and was still worse on
  all 7 seeds, including 2023-24 (38.54 → 40.33). Joint training is
  worth more here than fresher windows.
- Same lesson as D-29 to D-34 and AFEX D-48/D-55: on a small, highly
  correlated panel, extra flexibility costs more than it buys.

**Decision: not adopted, and step 2 (per-horizon tuning) not
recommended,** since it would build on a setup that starts behind. If
horizon-specific behaviour is still wanted, the cheaper route keeps the
shared model and changes only per-horizon loss weights or adds per-horizon
output layers. Low priority.

**Cost.** Three parallel 7-seed runs, about 45 minutes. A first attempt
was lost when the background job's time limit stopped it before Python
had flushed any log output; relaunched detached with unbuffered logs.

## D-62. Exchange rate and inflation as raw GRU inputs: much worse, not adopted

**Question.** The flagship never used FX. Would the official monthly naira
rate and headline inflation, added as sequence channels, help?

**What changed.** Branch `fewsnet-fx` (worktree `../ForecastModels_fx_worktree`,
commit 57afd75; code later carried onto `fewsnet-monthly`): `attach_macro` in
`src/data.py` adds both series point-in-time (a week sees last month's FX
average and inflation from two months back), as log-ratio channels like
diesel. `configs/build3_fx.yaml`; everything else as the flagship.

**Result.** 1,590 pairs: MAE 18.82 / 42.45 / 81.76 against the flagship's
16.33 / 30.45 / 46.75; worse on every seed (seed-paired t +16 to +29). The
monthly-cadence version (D-64) was also worse: 16.58 / 35.87 / 62.80.

**Why.** The official rate was pegged for years and then devalued in jumps,
so the standardised inputs left the training range: 15 sd in 2016 against a
training maximum of 4.3, and 6.4 to 8.5 sd in 2023-24 against 5.6.
Inflation reached 29.9% against a training maximum of 18.7%. In 2020, the
one devaluation inside the training range (1.3 to 2.0 sd), FX helped
slightly. The problem is the encoding, not the signal; D-65 and D-66 follow
from this.

**Decision: not adopted.**

## D-63. Kano against FEWS NET's own projections, and FEWS NET-style benchmarks

*Number note: an older entry, "D-63. Process error, and the finding it surfaced", sits out of
sequence between D-43 and D-44. This is a different entry; cite it as D-63 (Kano).*

**Question.** How does the GRU compare with what FEWS NET itself publishes,
and with the method FEWS NET documents?

**Kano, one against one.** FEWS NET price projection charts for Kano were
digitised and matched to GRU forecasts made at the same dates: mean
absolute error 9.4% for the GRU against 18.3% for FEWS NET over 6 forecasts.
FEWS NET's projected paths had MAPE 24.0% (Oct 2019), 18.7% (Feb 2023,
retail) and 7.4% (Oct 2025, API data). Six forecasts is a small sample;
read it as a sanity check, not a result.

**FEWS NET-style benchmarks.** The 2018 price-projection guidance (Annex V
decomposition; Annex VI Holt-Winters with constants chosen to minimise
in-sample error), implemented point-in-time on 1,539 pairs where both can
be fitted: GRU 16.62 / 30.71 / 46.84, Holt-Winters 19.70 / 36.84 / 53.49,
decomposition 66.70 / 77.96 / 101.70. FEWS NET adds analyst judgement on
top, which this does not reproduce.

**Where the code is.** Session scratch analysis of 2026-10-02 (digitised
charts and scripts), not in the repo; the monthly-grid Holt-Winters and
decomposition baselines are in `src/monthly_baselines.py` (D-64).

## D-64. Monthly-cadence evaluation: sound on its own terms, behind weekly; pinned

**Question.** Would the same model on monthly data, with monthly inputs
throughout, forecast as well? Owner's conditions: data to September 2024
only, a separate evaluation, no commodity pooling, and no FX, so cadence is
the only difference.

**What changed.** `docs/MONTHLY_PROTOCOL.md`; `src/build_monthly_panel.py`
(month price = mean of its weeks; owner decision 2026-10-02 to keep months
resting on a single week, 9 months, all in 2012-14), `src/monthly_baselines.py`,
`src/monthly_compare.py`; `load_panel(frequency="MS")` and month steps in
`src/walkforward.py`; `configs/build3_monthly.yaml`. Monthly grid: 1,477
pairs per horizon, horizons 1, 3, 6 months from month-end origins.

**Result, monthly grid.** GRU 14.20 / 30.40 / 48.85 against monthly naive
16.37 / 36.16 / 54.95: passes D-45 at every horizon.

**Against the weekly flagship.** Matched pairs (a weekly origin in the last 7
days of a month, its target week in the target month), both scored against
the target month's average: weekly 15.90 / 31.98 / 44.62, monthly 17.10 /
35.70 / 49.06. Weekly is significantly better at 3 and 6 months.

**Variant: month price = last observed week** (`--price-agg last`,
`configs/build3_monthly_last.yaml`; 2,034 of 2,080 months from the final
week). GRU 16.96 / 33.49 / 49.95 against its own naive 18.71 / 38.27 /
55.91, smaller margins than the mean version. Matched against the weekly
flagship on month-end prices: 20.64 vs 20.50 (tie), 38.44 vs 36.37 (weekly
better, p=.03), 50.43 vs 45.87 (weekly better, p=.004).

**Decision: pinned by the owner (2026-10-04).** Not a production candidate;
code kept, off by default. Monthly FX results are in D-65 and D-66.

## D-65. FX restructured, options 1 and 2: helps monthly, not weekly

**Option 1, overlay** (`src/fx_overlay.py`, no retraining). Adjusted forecast =
GRU x exp(beta_h x depreciation), beta fitted point-in-time on realised past
forecasts. Neutral on weekly, worse on monthly. Not adopted.

**Option 2, bounded summary features.** Six flat features, each a value in
[0, 1] so a record devaluation reads 1.0 rather than an extreme
(`attach_fx_summary`): expanding percentile ranks of 3, 6 and 12-month naira
depreciation and of inflation level and its 6-month change, and months
since the last month with a 10% or larger depreciation (capped at 24).
Source: the monthly official-rate file `data/external/fx_rate.xlsx`, a
month late for a weekly origin. Building it exposed a scaler fault:
`months_since_deval` is constant in early training windows, so its standard
deviation was about 1e-8 and dividing by it gave infinite MAE. `Scaler` now
leaves training-constant features unscaled; the flagship was re-run and is
unchanged.

| | 1 | 3 | 6 |
|---|---|---|---|
| Weekly, all six | 16.25 | 30.09 | 50.72 (worse, p=.011) |
| Weekly, FX only | 17.18 (worse, p<.001) | 30.86 | 50.33 (worse, p<.001) |
| Monthly, no FX (D-64) | 14.20 | 30.40 | 48.85 |
| Monthly, FX only | 13.68 | 28.48 | 41.42 |
| Monthly, inflation only | 13.95 | 28.03 | 45.31 |
| Monthly, all six | 14.32 | 28.63 | 42.86 |

Monthly FX-only against monthly no-FX: DM p=.013 / <.0001 / <.0001, seed t
-5.49 / -7.72 / -8.35, 7/7 seeds. Matched against the weekly flagship it won
at 6 months (40.91 vs 44.62, p=.021) and lost at 3 (34.98 vs 31.98).

**Why weekly failed.** A weekly origin saw last month's average rate, so the
June 2023 float reached weekly forecasts only in July; a month-end origin
saw its own month. That pointed to D-66.

## D-66. FX from the CBN's daily rate, read the day before each forecast

**Data.** `src/fetch_cbn_fx.py` rebuilds
`data/external/20261002_CBN_API_Nigeria_USDNGN_Daily_2001-12_2026-09_v1.csv`
from the CBN's public API (byte-identical, checked): 6,070 business days,
10 Dec 2001 to 30 Sep 2026; the model uses `centralrate`. Against the
monthly file the daily series averages about 1.3% lower before 2023 (a
level offset, which ratios ignore), but the monthly file understates late
2023: Dec 2023 805 against a daily average of 901.

**Features.** The four FX features of D-65 rebuilt from the daily rate
(`_fx_daily_features`, `data.fx_daily_path`): a trailing 5-business-day
median absorbs three one-day typos (1,376.80 on 9 Dec 2003, 74.52 on 28 Aug
2007, 66.09 on 1 Aug 2008) and the 15-20% day-to-day reversals of late
2023; ranks need 500 earlier business days; read the day before a weekly
origin, the last day of the month for a monthly one. The June 2023 float
now registers at the 21 June origin instead of 5 July.

**Result, weekly, 1,590 pairs** (`configs/build3_fxdaily_fxonly.yaml`):
16.17 / 30.09 / 44.18 against the flagship's 16.33 / 30.45 / 46.75. At 6
months DM p=.004, seed t -6.98, 7/7 seeds, 14/15 markets; seed SD 1.43 to
0.39. By period at 6 months: 33.83 to 27.89 (2015-19), 33.25 to 28.28
(2020-22), 96.56 to 104.96 (2023-24, worse). Blend: 47.38 to 46.43
(p=.053). Extended grid (`configs/build3_fxdaily_fxonly_extended.yaml`):
18.32 / 31.75 / 44.18 against 18.18 / 32.90 / 46.75 (p=.60, .16, .004); on
the 57 extension pairs alone the flagship is better at 1 month (69.79 vs
78.21) and daily FX at 3 months (78.16 vs 101.29), both p<.001 on n=57.

**Monthly with daily FX.** 14.09 / 28.79 / 40.50: no better than the monthly
file (worse at 1 month, p=.0002); its 6-month win over weekly disappears
(p=.32).

**Damping, not adopted** (`src/fx_damping.py`, no retraining). Rule fixed
in advance: within 12 months of a 10% monthly fall, mix the FX and no-FX
forecasts with a weight fitted point-in-time. The fitted weight stayed at 1
at 6 months; a fixed 0.5 made the blend worse (47.56 vs 47.38). The 2023-24
loss sits before the float, not after it: 6-month forecasts from Oct 2022 to
13 Jun 2023 erred 124.68 with FX against 79.47 without, and after the float
112.18 against 135.80. The pegged official rate read calm while maize
climbed; a parallel-market rate is the candidate fix.

## D-67. Look-ahead audit: diesel, rainfall and NDVI were used before publication

**Checked clean.**
- Daily-FX features: recomputed at 79 forecast dates (every week of May 2023
  to Feb 2024 included) from the file truncated at each date; identical.
  Monthly-file FX and inflation features, 25 months: identical.
- Walk-forward: training targets end before each cut; each forecast uses the
  most recent cut at or before its origin.
- Upstream prices are lagged 1 to 2 weeks.
- Price interpolation reaches past the origin for 2 of 1,601 origins.
- Blend: January origins could use December food CPI before release; at
  most 0.09 NGN/kg on any horizon.
- Not verifiable: how the 233 proxy-filled price weeks were built (331
  origins have one inside their 26-week window).

**The leak.** `panel_weekly.parquet` gives every week its calendar month's
state diesel price, published the next month, and fills missing months
(25.7% of diesel cells, Nov 2023 for every state) from the month after.
Rainfall and NDVI are interpolated between 10-day readings dated at their
start, so a week's value includes up to about 20 days after it. Every
variant in this log inherited this, the flagship included.

**Fix (D-67 option, `data.point_in_time_exog`).** Diesel: a month's value is
public on the 20th of the next month, held flat; interpolated months from
June 2015 are never published (the pre-2015 back-extension is kept: its
per-state ratio is constant, so it cancels in the log-ratio channel).
Median 2.1 months stale. Rainfall and NDVI: lagged 4 weeks. Both lags are
conservative assumptions, not confirmed release dates.

**Result, 1,590 pairs.**

| | 1 | 3 | 6 |
|---|---|---|---|
| Flagship, as reported | 16.33 | 30.45 | 46.75 |
| Flagship, as published | 16.59 (p=.11) | 31.20 (p=.008) | 48.73 (p<.001) |
| Daily FX, as reported | 16.17 | 30.09 | 44.18 |
| Daily FX, as published | 15.82 | 29.85 | 42.81 |
| Daily FX vs flagship, both as published: DM p | .004 | .035 | <.0001 |
| seed t (seeds better) | -7.74 (7/7) | -2.62 (5/7) | -6.42 (7/7) |
| markets better | 13/15 | 12/15 | 15/15 |

Seed SD, as published: flagship 0.24 / 0.88 / 1.77, daily FX 0.24 / 0.44 /
1.51, so daily FX passes D-45 at every horizon. MAPE 9.0 / 16.7 / 22.4%
against 9.4 / 17.4 / 25.7%. 2023-24 at 6 months: 104.50 to 96.66, so the
D-66 caveat largely came from the flagship seeing diesel early (the subsidy
removal and the float hit together). Blends, both as published: 16.65 to
16.22 (p=.012), 31.75 to 30.80 (p=.013), 48.52 to 45.79 (p<.001). Still
worse than naive in 2015-19 at every horizon (MAE -3.7 / -10.1 / -10.5%).

**Consequence.** Every number reported before this entry is somewhat
optimistic. The panel-regression workstream uses the same data build and
probably has the same leak; not checked.

## D-68. Owner decision: the daily-FX GRU with as-published inputs is the FEWSNET production model

**Decision (owner, 2026-10-05).** Production moves from the D-59 GRU
(`configs/build3.yaml`) to `configs/build3_fxdaily_fxonly_pit.yaml`: the same
GRU (lookback 26, hidden 128, 7 seeds, median) plus the four daily-FX
features of D-66, with diesel, rainfall and NDVI as published (D-67). The
point-in-time soft blend stays the companion. `configs/build3.yaml` is kept,
not archived, as the no-FX reference; it is no longer reported as
production.

**Production outputs.**
- `outputs/production_fxdaily_pit_extended/GRU_unconditional/`: the D-56
  grid (`--baseline data/baseline_h4h13_extended.parquet --require-horizons
  4 13`), as D-59 did. On the 1,590 historical pairs it reproduces
  `outputs/build3_fxdaily_fxonly_pit/` to 1.6e-5 NGN/kg.
- `outputs/regime_blend_soft_production/GRU/`: the blend.

| h | n | GRU MAE / MAPE | vs naive | direction | blend MAE / MAPE | D-59 production GRU, as reported |
|---|---|---|---|---|---|---|
| 4 | 1647 | 17.99 / 9.1% | +12.2% | 64.5% | 18.34 / 9.20% | 18.18 (p=.45) |
| 13 | 1647 | 31.77 / 16.6% | +28.4% | 65.0% | 33.87 / 16.41% | 32.90 (p=.11) |
| 26 | 1590 | 42.81 / 22.4% | +24.7% | 62.8% | 45.79 / 21.58% | 46.75 (p<.001) |

Seed SD 0.20 / 0.47 / 1.51. The last column is the old model with its
look-ahead, the strictest comparison available; against the old model with
inputs as published (D-67), the new one is significantly better at every
horizon.

**Why.** It passes D-45 against the previous flagship at all three horizons
once both use only published inputs (D-67), in 13, 12 and 15 of 15
markets. Its weak spot was the 2023-24 shock, and that largely came from the
old model seeing diesel early.

**Known limits, unchanged by this decision.**
- Worse than naive in 2015-19 at every horizon.
- On direction, always predicting a rise still beats it at 6 months.
- Not yet tested on 2024-26 out of sample. That is the test that broke the
  panel-regression workstream's model, where prices fell about two-thirds
  from the 2024 peak.
- The release lags behind "as published" are assumptions (D-67).
- The official rate was pegged before June 2023, and a parallel-market rate
  is the open fix (D-66).

**What changed in code.** `src/predict.py` now applies the same input steps
as `src/run.py` (as-published inputs, FX features), checked equal on 64 grid
windows; without this a live forecast would have used a different feature
set. `src/fetch_cbn_fx.py` rebuilds the CBN file, which is not in git.
`CLAUDE.md` and `RUNBOOK.md` updated.

## D-69. Relative prices and per-horizon GRUs on the extended grid: production still best

**Why.** Only four models had ever been scored on the D-56 grid; D-60 and D-61 were
scored on the 1,590-pair grid only. Both re-run from their experiment branches
(worktrees, unchanged code, `--baseline data/baseline_h4h13_extended.parquet`; per-horizon
runs with `--require-horizons` equal to their own horizon). Outputs:
`outputs/build3_relprice_extended/`, `outputs/build3_per_horizon_extended/`.

**Result, same 1,647 / 1,647 / 1,590 pairs.**

| Model | 1 | 3 | 6 | MAPE | vs naive | DM p vs production |
|---|---|---|---|---|---|---|
| Production (D-68) | 17.99 | 31.77 | 42.81 | 9.1 / 16.6 / 22.4% | +12.2 / +28.4 / +24.7% | |
| Relative prices | 18.06 | 32.20 | 47.83 | 9.2 / 17.2 / 26.5% | +11.8 / +27.4 / +15.8% | .81 / .53 / <.001 |
| Per-horizon GRUs | 18.74 | 34.86 | 48.84 | 9.7 / 17.9 / 25.9% | +8.5 / +21.4 / +14.1% | .015 / <.001 / <.001 |
| Old flagship (D-59) | 18.18 | 32.90 | 46.75 | 9.3 / 17.0 / 24.8% | +11.2 / +25.8 / +17.7% | .45 / .11 / <.001 |

Both experiments still use the pre-D-67 inputs (with the diesel and climate look-ahead),
which favours them; production is ahead or tied everywhere regardless. D-60 and D-61 stand.

## D-70. Out of sample, Oct 2024 to Aug 2026: the production model fails like the panel model did

**Question.** D-68 was adopted on 2015-2024 evidence. How does the production model do
on the two years after its data ends, when prices fell by about two-thirds?

**Data, applied as it would have been known** (`src/build_oos_2024_26.py`):
- Price after 2024-09-18: FEWS NET's monthly white-maize wholesale value (API, re-pulled
  2026-10-05, `..._v2.csv`; 342 values revised since the 2026-10-02 pull). A month's value
  is assumed public on the 15th of the next month and is held flat until the next one is
  public; missing months extend the hold. Nothing is interpolated.
- 9 markets continue monthly to Aug 2026 (Biu, Damaturu, Dandume, Ibadan, Kano, Kaura
  Namoda, Maiduguri, Mubi, Potiskum); 6 stop after Jan 2025 (Giwa, Gombe, Gujungu, Gwandu,
  Lagos, Saminaka). Every market is missing Oct-Nov 2024, Feb-Mar 2025, May-Aug 2025 and
  Oct 2025 at source.
- Diesel: two variants, FEWS NET market diesel spliced on (per-market 2023-24 ratio) and
  no new diesel; both then as published (D-67). Rainfall/NDVI: the original climate script
  run to 2026-09-30, identical to the panel on overlap; NDVI after its source ends is NaN.
  FX: CBN daily. Upstream: built from the same monthly steps (Ibadan's and Potiskum's
  upstream, Saminaka, freezes at its Jan 2025 value).
- Grid (`data/oos_grid_2024_26.parquet`): origins 2024-09-25 and the first Wednesday after
  each month's value is public, to 2026-07-15 (23); actual = FEWS NET's value for the
  target week's month, scored only where it exists; naive = the last published value, the
  same number the model starts from.

**Model.** `configs/build3_fxdaily_fxonly_pit_oos2026.yaml`: production, fitted once at
2024-09-25 on everything to 2024-09-18 (6,097 windows, 7 seeds) and frozen, as deployed in
Sept 2024. `src/run.py` gained `--cuts` (off by default) to pin that single fit date; one
run per horizon. The 2026-07-15 origin is lost to the NDVI gap (9 windows, logged).

**Result, 9 continued markets, latest price at most 13 weeks old** (`src/score_oos_2024_26.py`):

| | 1 | 3 | 6 |
|---|---|---|---|
| n | 108 | 108 | 90 |
| GRU MAE / naive MAE | 94.07 / 77.39 | 118.19 / 93.31 | 197.61 / 172.13 |
| vs naive | -21.5% | -26.7% | -14.8% |
| MAPE GRU / naive | 23.3 / 19.9% | 30.7 / 25.3% | 58.5 / 53.2% |
| predicted a rise / prices rose | 81.5 / 42.6% | 75.9 / 44.4% | 71.1 / 32.2% |
| mean error | +16% | +20% | +57% |

Worse than naive at every horizon (DM p<.001), with or without stale origins and on all 15
markets. The diesel variant changes MAE by under 2.5 NGN/kg. By target period at 1 month:
Oct 2024-Mar 2025, rises predicted 93% of the time against 0% actual (direction 7%);
Apr-Aug 2026, as prices rose again, slightly better than naive (33 vs 36; 3 months 50 vs
55). The 6 discontinued markets add 2 to 4 scorable forecasts each, all poor.

**Reading.** The FX features and as-published inputs did not protect the model from the
reversal: trained on a decade of mostly rising prices, it kept forecasting rises. In
2025-26 the naira strengthened, a combination (falling maize, firming naira) the training
data does not contain. This is the strictest version of the test: production retrains
every 13 weeks, and a frozen model never learns from the collapse.

**The 13-week rule with monthly data.** Interpolating up to 13 weeks (load_panel's
`price_interp_limit_weeks`, and AFEX's own fills) would put an unpublished next-month price
into almost every input window, and must never fill targets; not used. As a staleness
limit (forecast only when the latest price is at most 13 weeks old, i.e. one missed month
tolerated) it is recommended as an operating rule, for honesty rather than accuracy: here
naive is equally stale, so it does not change the verdict.

**Status.** D-68 stands as the best model on 2015-2024, but it is not shown to work after
the reversal. Next: the same test with quarterly retraining (D-71).

## D-71. Out of sample with quarterly retraining: slightly better than frozen, still worse than naive

**Question.** D-70 froze the model at Sept 2024. Production retrains every 13 weeks; does
learning from the published 2024-26 prices fix the out-of-sample failure?

**How the retrains learn** (`src/data.py`, `src/build_oos_2024_26.py`). The extended panel's
price column holds the as-published, held-flat values, right for inputs but wrong as
answers. A separate training-target column holds each month's real FEWS NET value on that
month's weeks, usable by a retrain only once published (15th of the next month); history rows
keep the weekly price as before. Months FEWS NET did not collect have no target, so a window
needing one is dropped. Panels without these columns are unchanged.

**Run.** Same config and grid as D-70; `--cuts` at the production cadence, every 13 weeks from
2024-09-25 (8 retrains to 2026-06-24); FEWS NET diesel variant.

**What the retrains had to learn from.** A training window needs all three targets (4, 13,
26 weeks ahead), and the missing months break most of them: windows with any post-Sept-2024
target grow from 0 at the first cut to 16, 76 (Mar to Dec 2025), 112 and 184 at the last,
against about 7,700 from 2012-2024.

**Result, 9 continued markets, latest price at most 13 weeks old.**

| | 1 | 3 | 6 |
|---|---|---|---|
| naive MAE | 77.39 | 93.31 | 172.13 |
| frozen (D-70) | 94.07 (-21.5%) | 118.19 (-26.7%) | 197.61 (-14.8%) |
| quarterly retrain | 93.5 (-20.8%) | 116.0 (-24.3%) | 186.8 (-8.5%) |
| quarterly vs frozen, DM p | .12 | <.001 | <.001 |
| quarterly vs naive, DM p | <.001 | <.001 | <.001 |
| predicted a rise, quarterly (frozen) / prices rose | 81 (81) / 43% | 70 (76) / 44% | 68 (71) / 32% |

Retraining helps a little at 3 and 6 months and mostly once Sept 2025 is published (Oct 2025
to Mar 2026 targets: 6 months 224 to 209, 3 months 136 to 126), but the model is still
worse than naive at every horizon and still predicts rises about 70-80% of the time.

**Reading.** Retraining cannot learn a reversal from about 2% new windows. The binding
constraint is the data: FEWS NET's monthly gaps leave too few complete training windows.
Options, not yet tried: allow windows with partial targets (a masked loss), or add AFEX
weekly prices where they exist. Both are code or data changes needing the owner's call.

## D-72. Out of sample with partial training targets: better at 1 and 3 months, still worse than naive

**Question.** D-71's retrains had too few complete training windows. Does counting a window
when only some of its targets are published help?

**Change** (`training.partial_targets`, off by default; `src/data.py`, `src/model.py`,
`src/run.py`). A window is kept when at least one of its 4/13/26-week targets is known by
the cut; unknown or unpublished targets are NaN and masked out of the training, validation
and checkpoint losses; target scaling uses only known targets. A missing target adds
nothing to the loss, and scoring still uses only months FEWS NET published. One side effect:
horizons with more known targets weigh more in training. Production is untouched: a
production smoke run is identical to the previous code (300 forecasts, max diff 0.0).

**Run.** `configs/build3_fxdaily_fxonly_pit_oos2026_partial.yaml`; same grid, 8 quarterly cuts.
Learnable post-Sept-2024 targets per cut: 0, 16, 296, 431, 431, 647, 998, 1,349 (D-71: at
most 184 windows). Partial windows also add 374 recent windows at the first cut.

**Result, 9 continued markets, latest price at most 13 weeks old.**

| | 1 | 3 | 6 |
|---|---|---|---|
| naive MAE | 77.39 | 93.31 | 172.13 |
| frozen (D-70) | 94.07 (-21.5%) | 118.19 (-26.7%) | 197.61 (-14.8%) |
| quarterly (D-71) | 93.5 (-20.8%) | 116.0 (-24.3%) | 186.8 (-8.5%) |
| partial targets | 90.6 (-17.1%) | 113.6 (-21.8%) | 189.1 (-9.9%) |
| partial vs quarterly, DM p | .018 | <.001 | <.001 (worse) |
| partial vs naive, DM p | <.001 | <.001 | <.001 |
| predicted a rise / prices rose | 74 / 43% | 60 / 44% | 79 / 32% |

**What changed, by target period.** At 3 months for Oct 2025 to Mar 2026 the model now
matches naive (109 vs 111; frozen 136): it has learned the fall. But it learned it late:
in the Apr to Aug 2026 rebound it predicts too few rises (3 months: 40% against 93% actual;
MAE 62 vs naive 55), so the gain at 6 months from D-71 is partly lost.

**Reading.** More training signal makes the model track the regime it has just seen, a
quarter or two behind each turn; with two turns in two years (collapse, then rebound) that
lag costs about as much as it gains. Still worse than naive at every horizon. Not adopted
for production; the option stays in the code, off.

## D-73. Real-price target and direction-balanced training; bias now reported for every run

**Why.** D-70 to D-72 showed the production model carries an "up" habit: over 2012-24
prices rose in 64% of 26-week windows, by +13.8% on average, and the target scaler bakes that
mean in. Out of sample it predicted +13% at 6 months while prices fell 24%.

**Changes (all off by default; production identical).**
- `training.real_target`: training targets are price changes net of expected food inflation
  (latest published food-inflation YoY, lag 2 months, x h/52); forecasts add it back
  (`run.py`, `predict.py`).
- `training.direction_balance`: rising and falling training windows (sign of the mean
  target, net of inflation when `real_target` is on) carry equal total weight.
- `metrics.bias_metrics`, written as `bias_metrics.csv` by every run and by
  `src/bias_report.py` for finished runs: over/under split with a sign test, mean (pct)
  error, rolling 12-forecast tracking signal per market (share of points outside +/-4; at 3
  and 6 months overlapping forecasts keep it high even without bias, so read it relatively),
  and Mincer-Zarnowitz on changes from the origin price (intercept 0 and slope 1 if unbiased;
  market-clustered errors; joint chi-square test). `score_oos_2024_26.py` reports it too.

**2015-2024, extended grid** (`outputs/d73_hist_*`; DM vs production):

| | 1 | 3 | 6 | over / under at 6 | mean % error at 6 |
|---|---|---|---|---|---|
| production | 17.99 | 31.77 | 42.81 | 37 / 63 | -4.5% |
| real target | 17.96 (p=.65) | 31.33 (p=.035) | 40.30 (p<.001) | 43 / 57 | -1.9% |
| direction balance | 18.05 (p=.53) | 31.82 (p=.79) | 42.77 (p=.89) | 37 / 63 | -5.6% |
| both | 18.07 (p=.27) | 31.22 (p=.016) | 40.24 (p<.001) | 44 / 56 | -1.3% |

Real target at 6 months: margin 2.51 against seed SD 1.19, passes D-45; at 3 months 0.44
against 0.77, does not. 2023-24 at 6 months: 96.7 to 82.8. Bias falls at every horizon.

**Out of sample 2024-26, quarterly retraining, 9 continued markets** (`outputs/d73_oos_*`;
DM vs D-71):

| | 1 | 3 | 6 |
|---|---|---|---|
| naive | 77.4 | 93.3 | 172.1 |
| quarterly (D-71) | 93.5 (-20.8%) | 116.0 (-24.3%) | 186.8 (-8.5%) |
| real target | 95.1 (-22.9%) | 124.8 (-33.8%) | 204.0 (-18.5%) |
| direction balance | 91.5 (-18.2%) | 108.9 (-16.7%) | 166.5 (+3.3%) |
| both | 95.1 (-22.9%) | 124.9 (-33.9%) | 203.5 (-18.2%) |

Real target is worse out of sample: official food inflation stayed at 20-40% through mid-2025
while maize fell, so the added expected inflation pushed forecasts further up. Direction
balance helps out of sample at every horizon and is the first variant ahead of naive at 6
months, but not robustly: 4 of 7 seeds beat naive (seed MAEs 159.8 to 207.3), the 5.6 NGN/kg
margin is inside seed noise (fails D-45), and it wins only Oct 2025 to Mar 2026 (193 vs 290)
while losing the other periods.

**Decision: neither adopted.** Real target improves 2015-24 and reduces bias but fails the
reversal; balance helps the reversal but is noise-level. Both stay in the code, off. The
result points to inputs that explain falls (import parity, harvest, policy), not to target
or weighting changes alone.

## D-74. Monthly GRU on the World Bank RTFP maize estimates: looks fine on the estimates, which miss the real fall

**Request (owner, 2026-10-07).** Run the model on `NGA_RTFP_mkt_2007_2026-09-28.xlsx` using the
estimated close price `c_maize_fao` for every market and month.

**What the file is.** World Bank Real-Time Food Prices, 74 markets, Jan 2007 to Sep 2026. The
observed maize column (`maize_fao`) is FAO GIEWS, which for Kano, Ibadan, Kaura Namoda,
Maiduguri ("Monday"), Lagos and Giwa equals FEWS NET's retail price to the naira and adds no
month FEWS NET lacks; Gombe's comes from another source and runs 0.6x to 1.7x FEWS NET's
level. `c_maize_fao` is the World Bank's modelled price, present for every month; under our
market names only Giwa, Gombe, Ibadan, Kaura Namoda and Lagos have any observation, so the
other 10 series are model output throughout. RTFP re-estimates history as data arrive, so the
series is not as-published.

**Build** (`src/build_monthly_rtfp.py`, `configs/build3_monthly_fxdaily_rtfp.yaml`): the monthly
daily-FX GRU (D-66) on a monthly panel May 2012 to Sep 2026 with price = `c_maize_fao`, upstream
= the upstream market's estimate, drivers from the D-70 extended weekly panel (missing diesel
months and NDVI after May 2026 carried forward: 245 and 64 market-months). Grid Sept 2015 to Mar
2026 origins, 1,905 pairs per horizon, actual and naive both the estimate; quarterly retraining.

**Result against the estimates** (`outputs/d74_monthly_rtfp/`):

| | 1 | 3 | 6 |
|---|---|---|---|
| GRU / naive MAE | 17.93 / 19.98 | 38.57 / 44.60 | 61.84 / 70.44 |
| vs naive (DM p) | +10.3% (<.001) | +13.5% (<.001) | +12.2% (<.001) |
| 2015-19 | -4.7% | -13.0% | -20.3% |
| 2020-22 | +7.1% | +7.5% | +10.0% |
| 2023 to Sep 2024 | +22.3% | +37.2% | +35.4% |
| Oct 2024 to Sep 2026 | +3.6% | -2.8% | -2.0% |

Bias: forecasts too low 55 / 60 / 63% of the time; Mincer-Zarnowitz slope 0.99 / 0.85 / 0.68.

**Against real FEWS NET wholesale prices** (same forecasts, where FEWS NET has a value): the
estimates sit on average 18% above FEWS NET, and 56% above it from Oct 2024. Out of sample the
forecasts miss real prices by a MAPE of 61 / 68 / 88%.

**Reading.** On the estimates the model is about level with naive in 2024-26, far closer than
on real data (D-70 to D-73: -17% to -34%), but only because the estimated series barely shows
the 2025 collapse (RTFP's Kano series, Jul 2026: estimate 544 against its own observation 381; the
Dawanau series this run used reads 576). The easier result comes from a
smoother target, not a better model. Not a usable data source for this workstream; the
estimates should not be used as inputs or targets for real-price forecasting.

**Correction (2026-10-08).** RTFP carries two series each for two of our markets: Dawanau
(estimate only) and Kano (152 observed months, FEWS NET retail via FAO); Maiduguri (estimate
only) and Monday market, Maiduguri (169 observed months). D-74 used the name matches, Dawanau
and Maiduguri, so both are pure model output. Against our last-week wholesale price the
observation-bearing series sit closer from Oct 2024 (Kano +29% rather than +45%; Monday +17%
rather than +42%). Per-market detail: `Downloads/20261008_FEWSNET-RTFP_MaizePriceComparison_PerMarketMonthly_v2.xlsx`.

---

## D-75. Monthly daily-FX GRU on the gap-filled FEWS NET panel: same picture as D-66, too little 2024-26 data to judge

**Request (owner, 2026-10-12).** Run the best monthly variant (D-66, `configs/build3_monthly_fxdaily_fxonly.yaml`)
on the gap-filled monthly panel, with results by period and by market.

**Data** (`src/build_monthly_gapfilled.py`, `configs/build3_monthly_fxdaily_gapfilled.yaml`). Prices from
`Downloads/20261012_FEWSNET_Maize_Monthly_GapFilled_Panel_v2.xlsx`: FEWS NET API monthly values (2,184
observed market-months, May 2012 to Aug 2026), plus 34 direct and 19 same-state fills from AFEX, NAERLS
(old crop only) and the Kaduna/Kano other source, and 78 linear fills of FEWS NET gaps of 2 months or
less. Rules: observed values never changed; level ratio = median FEWS/source over months before the gap
(at least 6, else unadjusted and flagged); Kano not source-filled (weak alignment). Training targets are
FEWS NET observed values only (`target_price`, known from the next month). load_panel's own
interpolation is off (`price_interp_limit_weeks: 0`; `_interpolate_within_span` now returns unchanged
for a limit of 0). Drivers as the RTFP build (D-74): monthly means of the extended weekly panel, not as
published. Grid: 15 markets, origins Sep 2015 to Jul 2026, actuals FEWS NET observed only; 50 origins
dropped because an interpolated input was anchored after the origin, 122 for no origin price. One run
per horizon (`--require-horizons h`), `outputs/d75_monthly_gapfilled/h{1,3,6}`.

**Result** (GRU vs naive, MAE, positive = GRU better):

| | 1 month | 3 months | 6 months |
|---|---|---|---|
| All (n 1,557 / 1,496 / 1,470) | +10.4% (p<.001) | +25.2% (p<.001) | +22.4% (p<.001) |
| 2015-19 | -4.0% | -17.3% | -33.7% |
| 2020-22 | +9.7% | +14.0% | +6.7% (p=.25) |
| 2023 to Sep 2024 | +20.9% | +42.3% | +46.4% |
| Oct 2024 to Aug 2026 (n 29 / 9 / 36) | -135.9% | +9.7% | +11.8% |
| D-66 on common pairs to Mar 2024, gap-filled vs original | +16.8 vs +14.2% | +21.8 vs +20.7% | +24.1 vs +27.3% |

MAPE 8.2 / 16.6 / 23.8% (naive 8.8 / 18.0 / 23.0%). Every market beats naive at 3 and 6 months; Ibadan
loses at 1 month (-5.8%). Bias: under-forecasts 53 / 57 / 60% of the time; Mincer-Zarnowitz slope 0.88 /
0.62 / 0.41.

**Reading.** On 2015-2024 the gap-filled panel changes little against D-66 (common pairs within 3
points, better at 1 and 3 months, worse at 6). The 2024-26 period cannot be judged: FEWS NET's May to
Aug 2025 gap (4 months, left unfilled by the 2-month rule) breaks every 6-month input window and the
12-month anchors through mid-2026, so only 29 / 9 / 36 forecasts score, and the 1-month loss rests on
29 of them. Monthly remains pinned; production stays weekly (D-68). Deliverable:
`Downloads/20261012_FEWSNET-GRU_Monthly_GapFilled_PeriodMarket_v1.xlsx`.

**D-75 update (2026-10-12): May to Aug 2025 recovered, panel v3, rerun.** FEWS NET's own export
(`Downloads/20261012_FEWSNET Price Data_v1.xlsx`) carries `value_one_year_ago` on the May to Aug 2026
rows, which gives May to Aug 2025 for 9 markets (Biu, Damaturu, Dandume, Ibadan, Kano, Kaura Namoda,
Maiduguri, Mubi, Potiskum): 36 market-months never published as a value. Every route that overlaps a
published value agrees exactly (2,259 of 2,259), so they enter as observed. Check of the fills they
replace: v2's 4 Dandume stand-in fills (AFEX Bakori) missed by 2.9% on average; a 4-month linear
interpolation would have missed by 9.6% (14.3% in the third month), carry-forward by 18.1%, AFEX Kano
by 21-35%, which supports both the 2-month cap and leaving Kano unfilled. Panel v3
(`Downloads/20261012_FEWSNET_Maize_Monthly_GapFilled_Panel_v3.xlsx`); the v2-panel run is kept at
`outputs/_archive/20261012_retired_v2panel/d75_monthly_gapfilled/` (retired 2026-10-12, with the v2 panel and its results workbook moved to `Downloads/_retired_20261012/`).

| Oct 2024 to Aug 2026 | 1 month | 3 months | 6 months |
|---|---|---|---|
| v2 panel (n 29 / 9 / 36) | -135.9% | +9.7% | +11.8% |
| v3 panel (n 146 / 102 / 114) | -28.4% (p<.001) | +3.4% (p=.37) | +15.6% (p<.001) |

2015 to Sep 2024 is unchanged to the decimal (no history changed). All periods: +8.7 / +23.0 / +21.8%
vs naive. On 2024-26 the monthly GRU loses at 1 month, ties at 3 and wins at 6 (MAPE 34.8% vs naive
43.5%). Not comparable to the weekly D-70 to D-73 test: monthly targets are month values, diesel and
climate are not as-published, filled prices are inputs, and a month-end origin ignores FEWS NET's
mid-next-month release. Deliverable: `Downloads/20261012_FEWSNET-GRU_Monthly_GapFilled_PeriodMarket_v2.xlsx`.

**D-75 as published (2026-10-12).** `configs/build3_monthly_fxdaily_gapfilled_pit.yaml`,
`src/build_monthly_gapfilled.py --published`: the forecast for month o is made on the 15th of o+1, after
FEWS NET's API release of month o (assumed, as D-70); FX read on the 14th (`fx_monthly_cutoff_day`, new in
`attach_fx_summary`; longest gap to a CBN rate day 4 days); diesel, rainfall and NDVI through month o-1
(diesel for month M public on the 20th of M+1, climate as D-67); training targets usable from their own
month. Same v3 panel, grid and model. `outputs/d75_monthly_gapfilled_pit/h{1,3,6}`.

| vs naive (MAE) | 1 month | 3 months | 6 months |
|---|---|---|---|
| All, as published (n 1,674 / 1,589 / 1,548) | +7.0% (p=.003) | +21.3% (p<.001) | +25.6% (p<.001) |
| All, month-end (above) | +8.7% | +23.0% | +21.8% |
| As published vs month-end, DM on the same pairs | worse, p=.023 | worse, p=.036 | better, p=.003 |
| 2015-19 | -9.3% | -15.9% | -20.1% |
| 2020-22 | +7.2% | +7.5% | +1.3% (p=.82) |
| 2023 to Sep 2024 | +20.3% | +41.6% | +53.9% |
| Oct 2024 to Aug 2026 (n 146 / 102 / 114) | -28.7% | +1.8% (p=.65) | +9.1% |

Applying the release lags costs a little at 1 and 3 months, as the weekly D-67 audit found, and helps
at 6 months, mainly by losing less in 2015-19. On 2024-26 the as-published monthly GRU loses at 1 month,
ties at 3 and wins at 6. It is still not like for like with the weekly test (month values as targets,
filled prices as inputs). Deliverable:
`Downloads/20261012_FEWSNET-GRU_Monthly_GapFilled_AsPublished_PeriodMarket_v1.xlsx`. Year-on-year check of
the month-end run against a point-in-time seasonal naive:
`Downloads/20261012_FEWSNET-GRU_Monthly_GapFilled_YearOnYear_v1.xlsx` (the seasonal pattern broke in the
GRU's worst years, 2019 and 2022; in 2018 and 2026 it held and the GRU still lost to it).

**D-75 production checks 1 to 4 (2026-10-12), on the as-published run.** Workbook
`Downloads/20261012_FEWSNET-GRU_Monthly_ProductionChecks_1to4_v1.xlsx`.
1. *D-45 bar:* PASS at 1/3/6 months (DM p .003 / <.001 / <.001; margin over seed SD 6.2 / 26.5 / 15.8).
   By period it fails 2015-19 at every horizon, 2020-22 at 6 months and 2024-26 at 1 and 3 months.
2. *Head-to-head with weekly production,* matched on market and target month, both scored on FEWS NET's
   month value (weekly forecasts issued a median 22 days earlier, the only way their target week lands in
   the same month). 2015 to Sep 2024: weekly better at 1 and 3 months (monthly 13% and 8% worse, DM and
   seed-paired t both clear), no winner at 6. Oct 2024 to Aug 2026: monthly better at all three (+67 / +34
   / +22%), driven by the weekly model's collapse there.
3. *Truncation test* (`src/truncation_test_monthly.py`; the gap-filled panel builder moved into the repo
   as `src/build_gapfilled_panel.py` with a cutoff argument, reproducing panel v3 exactly). Of 842
   sampled windows, 821 identical. Every difference traces to the 36 values recovered from
   `value_one_year_ago`: they become public only with the following year's row (May to Aug 2026), so
   scored origins from May 2025 to about May 2026 used them early (as window prices, as the origin price,
   as lag-12 anchors, and through Dandume's upstream link into Giwa and Saminaka). 48 sampled scored
   windows exist only because of them. Unscored windows that exist only through interpolation anchored
   after the origin confirm the grid rule works; such cells can still sit in training windows near a
   cut, as in the weekly model.
4. *Fills vs observed only* (`configs/build3_monthly_fxdaily_gapfilled_pit_obsonly.yaml`): on common pairs,
   2015 to Sep 2024, fills improve the margin over naive from +10.7 / +20.1 / +22.8% to +12.5 / +24.4 /
   +30.3% (DM p .026 / <.001 / <.001). Without fills only 18 / 9 / 28 forecasts score in 2024-26.
**Open.** The 2024-26 monthly result (and the head-to-head there) includes the recovered-value look-ahead
until the run treats those values as public only from their reporting row.

**D-75 owner decision (2026-10-12): the recovered values and the fills are accepted.** Owner instruction
("an order from the top"): the 36 May to Aug 2025 values recovered from FEWS NET's `value_one_year_ago`
are treated as available when the forecasts used them, and the gap fills stay; neither is to be revisited
as a look-ahead. Recorded so any 2024-26 monthly figure is read with it: those values became public only
with the May to Aug 2026 rows, so origins from May 2025 to about May 2026 rest on them
(`outputs/d75_truncation_test.csv`). Also recorded at the owner's request: on 2015 to Sep 2024 the weekly
production GRU beats the monthly one at 1 and 3 months on matched pairs (check 2), with no winner at 6
months. The owner's priority for the production choice is the 2024-26 period, where the monthly GRU
beats the weekly one at all three horizons.

**D-75 soft blend added to the monthly production setup (owner, 2026-10-12).** `src/regime_blend_monthly.py`
(the monthly counterpart of `src/regime_blend.py`: seasonal index from FEWS NET observed months, volatility
over 6 monthly changes, z_scale from readings before the origin; all point in time) on
`outputs/d75_monthly_gapfilled_pit` -> `outputs/regime_blend_soft_monthly_pit/`. Average weight on the
GRU 0.63; 357-370 forecasts per horizon have no seasonal index yet and stay GRU only. All years: +8.6 /
+19.6 / +23.8% vs naive (GRU alone +7.0 / +21.3 / +25.6%; blend vs GRU p .09 / .07 / .12). Oct 2024 to
Aug 2026: -19.8 / +0.4 / +19.5% (GRU alone -28.7 / +1.8 / +9.1%; p .03 / .78 / <.001). The monthly
production setup is therefore `configs/build3_monthly_fxdaily_gapfilled_pit.yaml` + this blend, pending
the remaining checks (8, 9, 13) and a recorded production switch.

**D-75 serving (2026-10-12).** Monthly production model trained with `--save-latest-cut-models`
(`outputs/d75_monthly_gapfilled_pit_serving/`, cut 2026-06-01, 7 seeds). `src/predict.py` now handles monthly
runs (publication-date FX cutoff, staleness in months) and `--blend` adds the point-in-time soft blend
(`regime_blend_monthly.blend`, reading observed months from the panel's `price_flag`). First live forecast:
`outputs/d75_monthly_gapfilled_pit_serving/predictions/2026-10-12.csv`, origin Aug 2026 (forecast date
15 Sep 2026), 11 markets with an Aug 2026 price, horizons 1/3/6, weight on the GRU 0.3 to 0.5.

**D-75 publication dates checked (2026-10-12).** `docs/PUBLICATION_LAGS.md` replaces the assumed release
dates with evidence. FEWS NET's API carries a `status_changed` timestamp per value: monthly maize is
usually public 1 to 5 days after month end, but the share of months public by the 15th of the next month
is 33% (2015-19), 78% (2020-22), 90% (2023 to Sep 2024) and 71% (Oct 2024 to Aug 2026), and Jan, Apr and
Sep 2025 appeared 10 to 13 months late (the 2025 pause). NBS diesel comes about 18 days after month end,
up to about 47 days. CHIRPS rainfall on HDX updates every 14 days, about 5 days behind; MODIS NDVI every
30 days, about 15 to 45 days behind, and is smoothed so recent values are revised. CBN is daily; NBS CPI
about the 15th. The Kaduna/Kano source reports within 6 days; AFEX and NAERLS release dates cannot be
confirmed from the files held. No model was rerun on these findings.

**D-75 data fragility documented (owner, 2026-10-12).** Out of the workstream's control, so recorded rather
than fixed: `docs/DATA_FRAGILITY.md` (seven markets without FEWS NET prices after Jan 2025; five months with
no FEWS NET value anywhere; late and revised FEWS NET months; three third-party fill sources carrying Giwa,
Saminaka and part of Dandume and Kaura Namoda, with unconfirmed terms; diesel switch in Oct 2024; revised
climate feeds; official FX only).

**D-75 direction analysis (2026-10-12)** on the monthly production setup (as published + blend),
`Downloads/20261012_FEWSNET-GRU_Monthly_DirectionAnalysis_v1.xlsx`. Benchmarks: always rise, always fall, last
month's direction, seasonal direction. Over all years the blend does not beat the best simple call at 1
or 6 months (61.0 vs 62.5% last month's direction; 64.3 vs 68.1% always rise) and is ahead at 3 months
without significance (66.3 vs 64.6%, p .08). It beats the best simple call clearly in 2020-22 and 2023-24
at 1 and 3 months, is near a coin toss in 2015-19, and in 2024-26 scores 50.4 / 66.7 / 80.7% against last
month's direction 66.1% (1 month) and seasonal direction 69.7 / 80.7% (3, 6 months). The model leans to
rises: it calls 71% of actual rises but 45% of falls overall, and 19% of falls at 1 month in 2024-26, when
last month's direction called 83% of the big moves. FEWS NET-only diesel rerun planned for 2026-10-13
(memory note).
**Direction follow-up (owner, 2026-10-12).** The weak calling of falls (19% of falls at 1 month in
2024-26) is parked until import-volume data are monitored, to test whether they catch these falls, and
until the pending expert meeting on the 2025 import influx.

**D-75 bias check: "too low, moves too little" (2026-10-12)**, monthly as-published GRU and blend. The bias
is not fixed in sign: forecasts are too low in rising spells (2023-24: 86% too low at 6 months, mean -14%)
and too high in falling ones (2024-26: 82% too high at 6 months, mean +35%). Forecast moves are about half
the size of real moves (move ratio 0.4-0.6 in every period); the median of 7 seeds is not the cause
(single seeds move about as little). Mincer-Zarnowitz slope by period: about 0 in 2015-19 (moves carry no
information there), about 1 in 2020-24 (well sized), 1.4 at 6 months in 2024-26 (too timid). Correction
of earlier wording: an overall slope below 1 (0.6-0.8 here, 0.68 for weekly production) means forecast
moves are larger than their accuracy supports, not that the model under-reacts. Post-hoc fixes, all point
in time, make things worse: a mean-bias correction, a Mincer-Zarnowitz rescale (all history or last 36
months) and a 1.5x amplification all lower the 2024-26 margin over naive (6 months: +9.1% GRU, -16 to -25%
corrected, +3.4% amplified). Reading: the bias is lag at turning points, the model following the trend it
has seen; the soft blend is the only adjustment that helps 2024-26. Fixes would need new information
(import volumes, parallel FX) or retraining (D-73's direction balance, not yet tried on monthly).

**D-75 losses to weekly, decomposed (2026-10-12)**, on the matched pairs of check 2. Each model is scored
against its own starting price (monthly: the month's FEWS NET value; weekly: the latest weekly price).
2015 to Sep 2024: the weekly starting price is 13.2% closer to the target month at 1 month (fresher data,
even though issued about 22 days earlier), 0.4-0.5% at 3 and 6. Skill over its own naive, monthly vs
weekly: +14.5 vs +12.8% (1 month), +26.6 vs +31.6% (3), +24.9 vs +22.0% (6). So the monthly model is not
worse at 1 month (the weekly edge is fresher data), is about 5 points less skilled at 3 months, and
better at 6. In 2015-19 both lose to their naive (monthly -11 / -17 / -15%, weekly -7 / -16 / -10%). In
2025-26 the weekly starting price was far off (its naive 257% worse than monthly's at 1 month), so the
weekly collapse there is largely stale weekly data.

**D-75 1-month losses in 2024-26, and the import hypothesis (2026-10-12).** Monthly production setup, 1 month,
Oct 2024 to Aug 2026 (n 146): naive MAE 27.2, GRU 34.9, blend 32.5. 71% of the GRU's error comes from months
when prices fell (48% of cases). From Jul 2025 to Jan 2026 the GRU forecast a rise every month (+0.4 to +9%
on average) while prices fell 4 to 12% a month. Momentum does not fix it: carrying last month's change
forward scores 37.6 and half of it 29.8, both worse than naive. Month-to-month persistence of changes is
not new (correlation 0.13-0.30 in every period). External accounts: a 150-day duty-free import window for
maize, rice and wheat from July 2024; Customs credits the Q1 2025 waivers (maize N45.3bn FOB) with 12-18%
lower prices; good 2024 and 2025 harvests; maize down more than 50% nationally in 2025. Import volumes
exist only quarterly from NBS (a few months' lag) and as annual USDA estimates, so as a 1-month warning
they would arrive late; a policy-event marker and a monthly import-parity gap (world maize price in naira
against the domestic price) are available sooner. Hypothesis kept open for the expert meeting.

**D-75 checks 8, 9, 12 results (2026-10-12)**, each against the as-published base run on the same pairs
(`outputs/d75_checks/`, configs in `configs/_checks/`). Margins vs naive, all years / Oct 2024 to Aug 2026,
at 1 / 3 / 6 months (base: +7.0 / +21.3 / +25.6 and -28.7 / +1.8 / +9.1).
- Reproducibility: rerun of h1 identical (max difference 0.0).
- Release lags. Diesel, rainfall, NDVI two months back: all years unchanged (DM p about .5); 2024-26
  -25.2 / +10.0 / +9.7 (better at 1 and 3 months, p .03 / .001). Naira read on the 7th: all years +7.8 /
  +22.8 / +25.0; 2024-26 -36.9 / +5.5 / +14.1 (worse at 1 month, better at 3 and 6). FEWS NET a month late
  (prices through o, forecast on the 15th of o+2, scored on the same target months): MAE 56% / 9% / 10%
  higher than the base at 1 / 3 / 6 months over all years, 81% / 35% / 1% higher in 2024-26. The FEWS NET
  release date is the assumption the results depend on; the driver lags are not.
- Brackets. Lookback 3: all years about equal (+8.0 / +21.3 / +24.1); 2024-26 -21.0 / +7.7 / +13.9, better
  at every horizon (p .000 / .008 / .008). Lookback 9: better at 1 month over all years (+9.4, p .001),
  worse in 2024-26. Lookback 12: worse in 2024-26 at every horizon. Hidden 64: worse at every horizon over
  all years. Hidden 256: no significant change. Lookback 3 is a candidate, but it was found by looking at
  2024-26, the period it would be judged on.

**D-75 import parity from the NADIH volatility workbook (2026-10-12).** `20261012_NADIH_FEWSNET_Maize-Volatility_v3.xlsx`
(sheet `Parity price`) carries monthly FOB maize (US$/t), naira rate, freight (US$/t) and customs duty, Jan
2006 to Sep 2026; landed parity at Apapa = (FOB + freight) x rate / 1000 x (1 + duty). Duty in the sheet:
30% to May 2023, 5% from Jun 2023, 0 from Aug 2024 (the duty-free window; the sheet keeps 0 to Sep 2026,
unconfirmed). Average FEWS NET price against parity: +154% in Aug 2024, then closing every month to -10%
by Nov 2025 and -21% in Jan 2026, after which prices stopped falling. Rank correlation of the gap with the
next domestic change (all markets): 2013-19 -0.01 / -0.12 / -0.22 (1 / 3 / 6 months); 2023-24 -0.25 / -0.53
/ -0.50; 2025-26 -0.40 / -0.68 / -0.75. A wide gap was followed by falls in exactly the period the model
missed. Unconfirmed: the FOB and freight sources and the duty after Dec 2024. Not yet a model input.

**D-75 parity gap added (2026-10-12).** `configs/build3_monthly_fxdaily_gapfilled_pit_parity.yaml`: the
as-published monthly production config plus one flat feature, log(market price / import parity) at the
origin (`src/data.py attach_parity`; parity file `data/external/20261012_NADIH_ImportParity_Maize_Monthly_2006-01_2026-09_v1.csv`
from the NADIH volatility workbook). 73,219 parameters. Same 4,811 pairs as the base. D-45 bar: PASS at 1 / 3
/ 6 months (DM p .0003 / <.0001 / <.0001; margin over seed SD 3.2 / 11.6 / 20.6).
Margins vs naive, GRU base -> GRU with parity (DM p of the difference):
- All years: +7.0 -> +8.4 (p .19), +21.3 -> +23.2 (.11), +25.6 -> +25.0 (.81); total +21.0 -> +21.6.
- 2015-19: total -16.8 -> -11.4 (p<.001). 2020-22: +4.9 -> +14.3 (p<.001). 2023 to Sep 2024: +43.9 -> +32.6
  (worse, p<.001).
- Oct 2024 to Aug 2026: -28.7 -> -17.1, +1.8 -> +17.1, +9.1 -> +42.6 (all p<.001); total +2.2 -> +28.2.
With parity the soft blend no longer helps 2024-26 (+6.8 at 3 months and +35.7 at 6 against the GRU's
+17.1 and +42.6). Falls caught at 1 month in 2024-26: 24% (base blend 19%). Caveats: FOB and freight
sources and the duty after Dec 2024 unconfirmed; the feature was chosen after seeing the 2025 fall.

## D-77. Owner decision: the monthly parity GRU is the FEWSNET production model

**Decision (owner, 2026-10-12).** Production moves from the weekly D-68 GRU
(`configs/build3_fxdaily_fxonly_pit.yaml`, now the reference) to
`configs/build3_monthly_fxdaily_gapfilled_pit_parity.yaml`: the monthly as-published GRU on gap-filled panel
v3 with the import-parity gap (D-75), without the soft blend. Basis: 2024-26, the owner's priority period,
-17.1 / +17.1 / +42.6% vs naive at 1 / 3 / 6 months (total +28.2%), D-45 PASS at every horizon; all years
+8.4 / +23.2 / +25.0%. [Corrected 2026-10-19 after the `load_grid` evaluation fix (entry "Evaluation bug fixed",
below): 2024-26 -17.1 / +21.9 / +34.5% (total +24.8%), all years +8.4 / +23.6 / +23.7% (total +21.2%); D-45
still passes.] Serving model: `outputs/production_monthly_parity_serving/` (cut 2026-06-01, 7 seeds),
`python src/predict.py --run-dir outputs/production_monthly_parity_serving`; first forecast 2026-10-12
(prices to Aug 2026, forecast date 15 Sep 2026, 11 markets).

**Falls caught** (share of real price falls the forecast called as falls), 2024-26, old monthly blend ->
parity GRU: 1 month 19% -> 44%; 3 months 29% -> 62%; 6 months 72% -> 80%. Error in falling months, 6
months: 190 -> 119 NGN/kg (naive 200). All years: 45 -> 50%, 56 -> 57%, 60 -> 54% (rises caught unchanged).

**Known limits.** Loses to naive at 1 month in 2024-26; weekly was better on 2015-24 at 1 and 3 months
(fresher data); the recovered values and fills are owner-accepted (D-75); parity's FOB and freight sources
and the post-Dec-2024 duty are unconfirmed; the parity input was chosen after seeing the 2025 fall.

**D-77 follow-up: FEWS NET-only diesel and lookback 3 (2026-10-12)**, each on the production parity GRU,
same pairs, `outputs/d77_checks/` (summary.csv), configs `configs/_checks/build3_monthly_parity_*.yaml`;
`src/build_monthly_gapfilled.py --fewsnet-diesel` (FEWS NET retail diesel for every month; 423
market-months before a market's first FEWS NET diesel stay missing, read as no change). Margin vs naive,
Oct 2024 to Aug 2026, 1 / 3 / 6 / total (production -17.1 / +17.1 / +42.6 / +28.2):
- A current diesel, lookback 3: -13.6 / +20.3 / +42.6 / +29.4 (total vs production p .10)
- B FEWS diesel lag 1, lookback 6: -13.5 / +13.5 / +37.4 / +24.6 (worse, p .0001)
- C FEWS diesel lag 1, lookback 3: -13.2 / +20.7 / +41.3 / +28.8 (p .44)
- D FEWS diesel lag 0, lookback 6: -16.5 / +12.0 / +37.3 / +23.7 (worse, p <.0001)
- E FEWS diesel lag 0, lookback 3: -13.2 / +17.5 / +44.4 / +29.9 (better, p .016)
All years (production +8.4 / +23.2 / +25.0 / +21.6): every variant is lower at 6 months (A +23.2 p .004,
E +23.3 p .024); E's total +21.3 (p .48). Every variant improves 1 month in 2024-26 by 3 to 4 points but
catches fewer 1-month falls than production (37-50% vs 44%) except B and D. Reading: FEWS NET-only diesel
alone does not help (B, D); lookback 3 does at 1 and 3 months in 2024-26. E is the best 2024-26 result,
small and found on the period it is judged on. Production unchanged.

**D-77 shadow (owner, 2026-10-12).** Variant E (`configs/build3_monthly_parity_fdiesel_l0_lb3.yaml`: FEWS NET-only
diesel of the origin month, lookback 3) runs alongside production; serving model
`outputs/shadow_monthly_parity_fdiesel_l0_lb3_serving/` (cut 2026-06-01, 7 seeds), first forecast 2026-10-12.
`src/compare_shadow.py` scores both models' live forecasts against FEWS NET observed months as they are
published. Owner's reason to prefer it: one diesel source, published on time since Nov 2025. Switch only if
its lead holds on new months.

**D-77 follow-up: upstream market lagged one month (2026-10-14).** The monthly panels give each market its
upstream market's price for the same month (both are FEWS NET values released together around the 15th of
the next month, so nothing is used early); the weekly lags of 1 to 4 weeks (`upstream_lag_weeks`) are carried
but not read. Check: `src/build_monthly_gapfilled.py --upstream-lag 1` (new option, default 0), panel
`data/panel_monthly_gapfilled_pit_uplag1.parquet`, config `configs/_checks/build3_monthly_parity_uplag1.yaml`,
outputs `outputs/d77_checks/uplag1/` and `uplag1_summary.csv`. Only `upstream_price` differs from the
production panel; grid identical (same 4,811 pairs). Margins vs naive, production -> lagged, at 1 / 3 / 6
months (DM p of the difference): all years +8.4 -> +5.3 (<.0001), +23.2 -> +20.8 (.001), +25.0 -> +20.7
(<.0001); Oct 2024 to Aug 2026 -17.1 -> -21.1 (.19), +17.1 -> +7.7 (.02), +42.6 -> +32.8 (<.0001); total
2024-26 +28.2 -> +19.2. Worse everywhere; the same-month upstream price stays (owner, 2026-10-14).
No upstream at all (`--no-upstream`: every upstream price blank, so the channel and its mask are zero; config
`configs/_checks/build3_monthly_parity_noup.yaml`, outputs `outputs/d77_checks/noup/`, both checks in
`upstream_checks_summary.csv`): all years +6.4 / +20.8 / +21.2 (p .006 / .002 / <.0001), 2024-26 -19.4 / +9.0
/ +32.6 (p .34 / .02 / <.0001), total 2024-26 +19.7; falls caught at 3 months 2024-26 62% -> 47%. About the
same as the 1-month lag: the upstream information is worth about 9 points of the 2024-26 total, and only when
it is the same month.

**D-75 follow-up: a 2026 price file as a fill source for Potiskum, Mubi and Giwa (owner, 2026-10-15).**
`Price Data From January Till Date.xlsx` (white maize, Dec 2025 to 28 Sep 2026, 8 markets, collector
unconfirmed; its Giwa and Pambegua values track the Kaduna/Kano other source within a few NGN/kg, so it is
probably the same collector over more states). `src/build_gapfilled_panel.py --extra-2026 <file>` adds it as
a same-market source for Potiskum, Mubi and Giwa (same-market sources now always rank before stand-ins, which
leaves v3 unchanged); `--through 2026-09` adds months FEWS NET has not released. Off by default: the default
build still reproduces panel v3 exactly. Entry errors dropped: bag weights over 200 kg and per-kg values over
twice bag price / weight (9 rows). Panel v4 (`20261015_FEWSNET_Maize_Monthly_GapFilled_Panel_v4.xlsx`) equals
v3 through Aug 2026 (Potiskum and Mubi have no gaps there; Giwa keeps the other source) and adds Sep 2026:
Potiskum 385.87 (405 x 0.9528, 9 overlap months), Mubi 290.50 and Giwa 340.00 (unadjusted, fewer than 6
overlap months), plus AFEX for Dandume and Saminaka. Production still runs on v3; v4 needs the monthly panel
extended to Sep 2026 before a model can use it. Lashe Money is a market in Biu town (owner): against FEWS
NET Biu the ratio is 0.92 to 1.05 over Jan-Aug 2026 and monthly changes correlate 0.65 (against Maiduguri
1.10 to 1.36 and 0.09), so it is a stand-in for Biu, not Maiduguri: Sep 2026 Biu 318.11 (315.71 x 1.0076,
8 overlap months). Other markets: Hadejia (Jigawa) runs 8% above Kano but Kano is not source-filled; Biliri and Kumo (Gombe) have no
FEWS NET overlap since Gombe stopped in Jan 2025; Pambegua duplicates sources already used and ends Jun 2026.

**D-75 follow-up: new crop removed from AFEX fills (owner request, 2026-10-16).** The AFEX weekly panel's
narrow new-crop rule (a "new" quote is dropped only in weeks where the same market also reports an untagged or
old one) left new crop in some harvest months: Dandume Sep 2026 279 NGN/kg in the panel against 345 for the
reporter's "White maize hybrid Old" quotes alone (the "White maize New" quotes ran 218 to 291). Comparing the
panel with the reporters' WhatsApp messages (`WhatsApp Chat - AFEX Price Update (1).zip`, parsed by
`src/afex_chat.py`): in months with no new-crop quote the two agree to a median 1.2%; in months with both, the
panel sits up to 26% below old crop (Tundun Saibu Sep 2023, Danja and Saminaka Oct 2024, Dandume Sep 2026).
`src/build_gapfilled_panel.py --afex-chat <_chat.txt>` replaces those AFEX cells (76) with the old and untagged
quotes; off by default (the default build still reproduces v3). Panel v5
(`20261016_FEWSNET_Maize_Monthly_GapFilled_Panel_v5.xlsx` = v4 plus this option) changes 19 cells against v4:
Dandume Sep 2026 267.82 -> 330.71, Saminaka Oct 2024 465.4 -> 586.9, Dandume Oct 2025 327.5 -> 344.5, the rest
under 1% (level ratios shift slightly). September-origin forecasts on v5 (`outputs/d77_checks/sep2026_v5_serving/`)
move for Dandume and for the three markets whose upstream market is Dandume (Biu, Giwa, Saminaka); Mubi and
Potiskum are unchanged within 1.3 NGN/kg. Parser limits: bag weights default to 100 kg when none is written;
prices are the midpoint of the quoted range.

**D-77 follow-up: panel v7 evaluated (2026-10-19).** Gap-filled panel v7 = v3 + corrected AFEX maize panel v2
(narrow new-crop rule, harvest check, Sep 2026 extract re-tagged; `--afex-maize`) + the 2026 price file
(`--extra-2026`) + FEWS NET same-market RETAIL as the first fill source and Damaturu <- 2026-file Potiskum
(`--fews-retail`). Inside the model window it changes 71 cells against v6 (68 fills, mostly May 2012 to late 2013 for
Kaura Namoda, Giwa, Dandume and Kano; 3 Ibadan interpolations replaced by retail) and adds 45 Ibadan pairs to the
grid. Config `configs/_checks/build3_monthly_parity_v7.yaml`, outputs `outputs/d77_checks/v7/`. On the 4,811 pairs
shared with production, margins vs naive at 1 / 3 / 6 months, production -> v7 (DM p of the difference): all years
+8.4 -> +6.6 (<.0001), +23.2 -> +22.9 (.35), +25.0 -> +23.5 (.0003); Oct 2024 to Aug 2026 -17.1 -> -18.8 (.15),
+17.1 -> +13.7 (.008), +42.6 -> +37.9 (<.0001); total 2024-26 +28.2 -> +24.2. v7 still passes D-45 at every horizon
but is worse than production; production stays on v3. Separated with v6 (v3 + corrected AFEX maize v2 + 2026 file,
`configs/_checks/build3_monthly_parity_v6.yaml`, `outputs/d77_checks/v6/`; 13 model-panel cells differ from production,
same pairs): v6 matches production (all years +8.4 / +23.2 / +25.0, 2024-26 -17.1 / +17.1 / +42.7, total +28.3 against
+28.2), so the AFEX corrections are neutral and the whole v7 drop comes from the FEWS NET retail fills (v7 vs v6, 2024-26:
3 months p .007, 6 months p <.0001; all years 1 month p <.0001). Retail fills not adopted.

**D-77 follow-up: three attempts at the 2024-26 1-month loss (2026-10-19).** Diagnosis first: the 1-month loss in Oct
2024 to Aug 2026 (-17.1% vs naive, 146 forecasts) sits almost entirely in December and January targets (Dec 2024, Jan
2025, Dec 2025, Jan 2026): the model expected the usual post-harvest rebound (+2% to +10%) and prices kept falling
(-1% to -12%). Without the Dec 2024 and Jan 2025 targets the margin is -2.2%. All runs on the production pairs,
`outputs/d77_checks/idea{4,5,1}/`, configs `configs/_checks/build3_monthly_parity_{nolag52,nofourier,noseason,dirbal,nowcast}.yaml`.
- Idea 4, mute the learned season (1 month only). No same-month-last-year anchors (`explicit_lag52: false`): 2024-26
  -17.1 -> -9.2 (p .03), all years +8.4 -> +8.7 (p .75), but 2024-26 outside Dec/Jan +3.3 -> -3.0 (p .06). No Fourier
  terms: no change. Both: -13.2. The failed rebound comes from the anchors; removing them trades normal months for the
  two bad winters.
- Idea 5, direction-balanced training (`training.direction_balance: true`, D-73): all years +8.4 -> +9.5 (p .006) and
  +23.2 -> +24.9 (p<.0001) at 1 and 3 months, 6 months unchanged; 2024-26 unchanged within noise (-16.6 / +18.8 /
  +43.0); falls caught at 1 month 50 -> 55% (all years). A general gain, not the fix.
- Idea 1, early-month source signal (`src/build_nowcast.py`, `features.nowcast_path`, data/external/20261019_Nowcast_
  EarlyMonth_v1.csv): log change of the market's own AFEX or 2026-file price from month o to the 1st-14th of o+1, public
  before the forecast on the 15th. 157 market-months, 7 markets; correlates 0.62 with the next FEWS NET monthly change
  (right sign 72%). As a model input it barely helps at 1 month (all years +9.1, 2024-26 -15.8, both n.s.) and hurts
  elsewhere (2024-26 3 months +17.1 -> +12.6, p .016; all years 6 months +25.0 -> +22.2, p .0007): too few examples
  for the network. Used directly instead, at 1 month only, where the signal exists (forecast = naive x exp(k x
  signal), 119 of 1,674 forecasts, 29 of 146 in 2024-26): k=1 all years +8.4 -> +11.0 (p .010), 2024-26 -17.1 ->
  -11.6 (p .13); k=0.5 2024-26 -10.2 (p .02), all years +9.7 (p .15). On the covered forecasts alone, 2024-26 goes
  from -14.1% to +11.4% (k=1). k was not tuned out of sample; the rule depends on AFEX and the 2026 file staying current.

**Retail monthly GRU, a separate series (2026-10-19).** FEWS NET white maize RETAIL, observed only, no fills or proxies
(owner rule; `Downloads/20261019_FEWSNET_Maize_Monthly_Retail_Panel_v1.xlsx` -> `src/build_monthly_gapfilled.py --published
--suffix _pit_retail`), production settings otherwise (`configs/_checks/build3_monthly_parity_retail.yaml`,
`outputs/d77_checks/retail/`). All years: MAPE 9.2 / 17.5 / 23.3% at 1 / 3 / 6 months (wholesale 8.3 / 15.9 / 22.0),
vs naive +8.7 / +18.4 / +20.8% (wholesale +8.4 / +23.2 / +25.0), falls caught 40 / 49 / 49% (wholesale 50 / 57 / 53).
Oct 2024 to Aug 2026: no 1- or 3-month forecasts and 29 at 6 months, because FEWS NET retail has 5 months in 2025 and
the model needs 6 unbroken months plus the price a year earlier. NBS state retail prices (`Downloads/done/20261013_NBS_
Maize_Retail_Prices_NADIHPrices_v1.xlsx`) were considered as proxies and declined by the owner: they end Oct 2024, track
FEWS NET market retail weakly (monthly change correlation 0.13-0.41) and 16% of them are NBS's own zone proxies.
Without the year-earlier anchors (`..._retail_nolag52.yaml`, `outputs/d77_checks/retail_nolag52/`): all years +8.0 /
+15.6 / +10.8% vs naive (the anchors matter at 3 and 6 months); 2024-26 now has 36 / 18 / 29 forecasts, all with targets
in May-Aug 2026 (1 and 3 months) or Dec 2024-Jan 2025 (6 months): retail +2.7 / +0.4 / +18.4% vs naive, against
wholesale production on the same market-months -4.4 / -25.0 / +57.2%. Too few recent forecasts to judge.

**Evaluation bug fixed: longer-horizon pairs dropped when the 1-month target month is missing (2026-10-19).**
`src/data.py load_grid` took each origin's price from the FIRST horizon's naive column (`naive_h1`). With per-horizon
runs (`--require-horizons 3` or `6`), an origin whose 1-month target month has no FEWS NET value had no 1-month row, so
origin_price was NaN and `build_grid_windows` dropped its valid 3- and 6-month pairs as "bad_actual_or_origin_price".
Affected: the monthly production grid 39 pairs at 3 months and 26 at 6 (36 and 20 of them with targets in Oct 2024 to
Aug 2026), the retail v2 grid 33 and 21. 1-month results, training windows and live forecasts are unaffected (training
reads the panel, not the grid; predict.py has no grid). Fix: origin price from whichever horizon has a row (naive is the
origin price at every horizon); test `test_load_grid_origin_price_when_first_horizon_has_no_row`. Production re-scored
into `outputs/d77_checks/gridfix/production/` (forecasts on previously scored pairs unchanged): 3 months all years
+23.2 -> +23.6 (n 1,589 -> 1,628), Oct 2024 to Aug 2026 +17.1 -> +21.9 (n 102 -> 138); 6 months all years +25.0 ->
+23.7 (n 1,548 -> 1,574), Oct 2024 to Aug 2026 +42.6 -> +34.5 (n 114 -> 134). D-45 still passes at both. The D-77
headline figures, docs/MODEL_STATUS.md, CLAUDE.md and the decks quote the pre-fix numbers; not yet updated (owner to
decide). Retail v2 re-scored into `outputs/d77_checks/gridfix/retail_v2/`: 3 months 2024-26 n 9 -> 23.
Owner decision 2026-10-19: the docs carry the corrected numbers. Production's evaluation folder now holds the
re-scored 3- and 6-month runs (`outputs/d75_monthly_parity_pit/h3`, `h6`); the pre-fix runs are in
`outputs/_archive/20261019_pre_gridfix/`. Totals: 2024-26 +28.2 -> +24.8% (418 forecasts), all years +21.6 -> +21.2%.
Shadow variant E re-scored the same way (`outputs/d77_checks/gridfix/shadowE/`): 2024-26 total +25.0% against
production's +24.8% (p .73; before the fix +29.9 against +28.2, p .016), 1 month -13.2 against -17.1 (p .048), 3 and
6 months level; all years +20.7 against +21.2. Its case for a switch now rests on 1 month only.

**Checks from the analyst's v3 regression model (2026-10-21).** Four one-line changes to the production parity config
(`configs/_checks/build3_monthly_parity_{wkexit,dutygate,producers,nodiesel}.yaml`; switches in `src/data.py
attach_checks`, all off by default; features from `src/build_extra_signals.py`), scored against production on shared
pairs with the analyst's keep rule (better in both 2019-24 and 2025-26 targets). Outputs `outputs/d77_checks/v3ideas/`,
table `summary.csv`. Points = change in % better than naive, check minus production; 2019-24 / 2025-26.
- wkexit, where the month ended against its own FEWS NET weekly average (national and market-relative). The public
  API serves only monthly averages and `data/panel_weekly.parquet` ends 2024-09-18, so the signal is 0 (mask 0) from
  Oct 2024. 1 month +17.3 / +4.3 (all years MAPE 8.30 -> 7.18%, p < .001; 2025-26 p .19, no signal there, so that gain
  is a training side effect); 3 months +5.4 / +0.1; 6 months +3.0 / -2.7. Passes at 1 and 3 months. Needs weekly
  quotes after Sep 2024 before it can run live. Uncertain: that every week of month o is public by the 15th of o+1
  (assumed, since the monthly value is their average).
- dutygate, parity gap only in 0%-duty months (Aug 2024 on in the parity CSV, which still shows 0% to Sep 2026): 1
  month 0.0 / -11.2, 3 months -0.6 / -24.6, 6 months +9.0 / -37.7. Fails. The always-on gap carries information in
  duty years too, and the gate has no end (the analyst's window also requires local price above import cost).
- producers, a chain-linked index of Dandume, Saminaka, Giwa, Kaura Namoda and Gwandu Dodoru (1- and 3-month change,
  market gap to it): 1 month +1.3 / +2.9 (all years p .002), 3 months +1.1 / -4.7, 6 months +1.9 / -8.0. Passes at 1
  month only.
- nodiesel: 1 month -1.7 / +0.9, 3 months +0.7 / -5.0, 6 months -2.3 / -5.9. Fails; diesel stays (the analyst
  dropped it from a different model).
Production unchanged.
- wkexit_producers, both signals together (`extra_flat_path` now takes a list): 1 month +16.8 / +4.9 (all years MAPE
  8.30 -> 7.24%), 3 months +3.1 / -3.7, 6 months +5.1 / -4.2. Passes at 1 month only and adds nothing over wkexit
  alone (+17.3 / +4.3; 2025-26 difference within noise); at 3 months it is worse than wkexit alone in 2025-26.

**Head-to-head with the analyst's v4 workbook (2026-10-21).** `Maize_Forecast_v4_White.xlsx` (Downloads) has no saved
formula results; recalculated headless in LibreOffice, it reproduces the workbook's own stated errors (feature model 1
month 6.7%, blend 3 / 6 months 15.9 / 20.3%). His recommended model (feature model at 1 month, import switch at 3 and 6)
against production on shared (market, origin, horizon), scored on our FEWS NET observed actuals (his agree on 100% of
pairs); MAPE, all years / 2025-26 targets: 1 month GRU 7.65 / 8.02, his 6.66 / 6.77 (naive 8.35 / 7.28); 3 months GRU
15.26 / 19.07, his 15.59 / 16.08; 6 months GRU 19.88 / 29.16, his 19.14 / 27.95. Geometric mean of the two: 6.45 /
6.55, 14.68 / 16.60, 18.17 / 26.29, better than production at every horizon (p < .001 at 1 month, .001 at 6 months all
years; 3 months p .30 all years, < .001 in 2025-26). His 3- and 6-month edge in 2025-26 is the import switch (his
feature model alone: 18.79 and 35.49). Outputs `outputs/d77_checks/v4_head_to_head/`. The FEWS NET API does serve weekly
quotes: `marketpricefacts/?format=json&fields=simple&schedule=Weekly&dataseries=<id>` (Kano Dawanau white 15045 has
weeks to 2026-08-26); `collection_schedule=Weekly` without a dataseries returns monthly rows only, which is what
2026-10-21's weekly check assumed. Not verified: when each weekly quote is published.
- Weekly signal rebuilt from the FEWS NET API (2026-10-21; `src/fetch_fewsnet_weekly.py`, every row source FEWS NET
  "Nigeria, Price (weekly)", 8,889 quotes, identical to `data/panel_weekly.parquet` on its 8,278 overlapping weeks).
  After Sep 2024 the signal exists for Dec 2024, Jan 2025 and Nov 2025 to Aug 2026 (9 live markets). Month-end weeks
  entered the API a median 5 days after the week in 2026; 73% by the 15th of the next month in 2025-26. Two checks:
  wkexit_v2 (all weeks): 1 month +17.4 / -2.1 (fails); split by origin, +8.6 points where the signal exists in
  2025-26 (n 95) and -10.3 where it is missing (n 49): trained on almost-complete history, the model handles a missing
  month badly. wkexit_v3pub (only weeks in the API by the 15th of o+1; pre-2024 timestamps include later edits, so it
  drops many weeks that were public): 1 month +4.8 / +6.0 (p .003), passes; better where the signal exists (+6.6) and
  where it does not (+5.7); 3 months -1.1 / +1.3, 6 months +1.0 / +1.5, neither significant. Outputs
  `outputs/d77_checks/v3ideas/wkexit_v2`, `wkexit_v3pub`.
- Three more checks (2026-10-21, 16:44). wkexit_v2_drop (wkexit_v2 with the extra block hidden on a random 30% of
  training rows, `features.extra_flat_dropout`, `src/run.py`): 1 month +14.5 / +1.8 (all years MAPE 8.30 -> 7.32%),
  3 months +3.3 / -3.6, 6 months +3.3 / +4.3; passes at 1 and 6 months. 2025-26 at 1 month: +9.1 where the signal
  exists, -3.8 where it is missing (wkexit_v2: -10.3). importwin (the analyst's window, 0% duty and national price above
  parity, ON Aug 2024 to Sep 2025 as in his workbook, added beside the always-on gap): 1 month -0.4 / -2.6, 3 months
  +1.5 / -6.4, 6 months -0.9 / -9.0; fails. His gain comes from a 50/50 mix with a separate window-only model, not
  tested yet. crossmkt (out of line with the usual 12-month gap to the national mean; own 1-month jump): 1 month
  -1.6 / +3.5, 3 months 0.0 / +2.1, 6 months -1.4 / -0.2; fails.

**Joint forecast with the analyst's Inflation Adjusted model set up as a candidate (2026-10-26).** His code
(`refit_feature_model_v4.py`, `v2_models.py`, received 2026-10-26) is copied unchanged into `vendor/analyst_v4/`; run
in isolation it reproduces his workbook's stored weights (max difference 4e-6) and forecasts (6e-8 relative) on every
shared forecast, and his headline figures: white maize 6.7 / 15.6 / 19.8% at 1 / 3 / 6 months (feature model at 1,
import switch at 3 and 6); his PDF's 6.6 / 15.2 / 18.8% score white and yellow together
(`outputs/d77_checks/v4_refit_check/`). `src/analyst_forecast.py` runs it from a copy of his workbook
(`data/external/analyst_v4/`) and exports his forecasts (identical to the isolated run to 6e-13);
`src/joint_forecast.py` combines them with the GRU: our origin price x the geometric mean of the two predicted
changes (the plain geometric mean wherever the origin prices agree, which is every live market for Aug 2026).
Backtest on the shared production forecasts (`outputs/joint_forecast/backtest/`), MAPE GRU / analyst / joint, all
years: 1 month 7.65 / 6.66 / 6.45, 3 months 15.26 / 15.59 / 14.68, 6 months 19.88 / 19.14 / 18.17; Oct 2024 to Aug
2026: 8.16 / 6.78 / 6.64, 17.89 / 15.76 / 15.89, 27.18 / 26.98 / 24.90. Keep rule (points vs naive, joint minus
GRU, 2019-24 / 2025-26): 1 month +13.4 / +22.8, 3 months -0.8 (p .43) / +12.7, 6 months +2.1 / +2.6; passes at 1 and 6
months, misses at 3 by 0.8 points in 2019-24. Live joint forecasts from Aug 2026 for all 11 markets:
`outputs/joint_forecast/predictions/2026-10-12.csv`. Not production. Monthly run: refresh his workbook's input tabs,
`src/analyst_forecast.py`, then `src/joint_forecast.py live` on the GRU's predictions file.

**GRU input attribution (2026-10-26).** `src/gru_attribution.py`: integrated gradients (32 steps, baseline = every
scaled input at its training mean) on the 7 serving checkpoints, grouped into 8 input themes; pushes add up to each
forecast within a median 0.06% (log). Typical push (median absolute), 1 / 3 / 6 months, over 1,641 forecasts Jan 2017 to
Aug 2026 (`outputs/gru_attribution/typical_push.csv`): exchange rate 1.6 / 6.2 / 7.1%, gap to import cost 1.7 / 4.7 /
7.8%, time of year 1.5 / 4.7 / 8.8%, upstream market 1.7 / 3.3 / 6.2%, recent prices 0.8 / 2.7 / 2.6%, year-earlier
prices 1.1 / 2.6 / 5.9%, rainfall and NDVI 1.0 / 2.7 / 7.1%, diesel 0.2 / 0.6 / 0.6%. Describes today's serving model
(trained to Jun 2026) applied to past months, not each past forecast's model. Saminaka, Aug 2026 to Nov: time of year
-11.1%, exchange rate -9.6% (official naira strengthening), import gap +10.5%, upstream -0.7%; the analyst's model has
the naira at +1.2% (street rate) and producing areas at +9.3%. Decks: Downloads
`20261026_Augmentum_Deck_FEWSNET-GRU_HowGRUWorks_v1.pptx`, `20261026_Augmentum_Deck_FEWSNET-GRU_JointForecast_v1.pptx`.

**Joint forecast production checks (2026-10-29), proposed as the FEWSNET flagship; approved as D-78 below.**
The analyst's model now runs "as published": his headline inflation is lagged one month (NBS publishes month o's CPI
around the 15th-16th of o+1), changing his 3- and 6-month forecasts by a median 0.07% (max 2.7%) and his accuracy not
at all (`src/analyst_forecast.py`; `--as-in-workbook` reproduces his workbook). Checks, same boxes as D-77, shared
forecasts Jan 2017 to Aug 2026 (`src/joint_production_checks.py`, `outputs/joint_forecast/production_checks/`):
1. D-45 bar, all years: PASS at 1 / 3 / 6 months (DM p < .001 against naive at each; margin over seed SD 24.2 / 31.8 /
   76.0; GRU-only on the same forecasts passes too). Oct 2024 to Aug 2026: passes at 3 and 6, not at 1 (DM p .09;
   the GRU alone loses to naive there).
2. Accuracy, MAPE joint / GRU / naive, all years: 6.45 / 7.65 / 8.35, 14.69 / 15.26 / 18.30, 18.18 / 19.88 / 23.83;
   Oct 2024 to Aug 2026: 6.64 / 8.16 / 7.29, 16.04 / 17.89 / 22.51, 25.00 / 27.18 / 42.70. Joint vs GRU DM p < .001 at
   1 and 6 months all years, .33 at 3. Keep rule (points, 2019-24 / 2025-26): +13.4 / +22.8, -0.7 / +11.6 (p .49),
   +2.1 / +2.2.
3. Direction right, all years, joint vs GRU: 72 / 64%, 74 / 72%, 72 / 73%; falls called 56 / 46%, 56 / 54%, 62 / 55%.
   Median error 2024-26: +0.8 / +4.4 / +21.2% (GRU +1.6 / +6.3 / +23.5%).
4. Look-ahead: his code passes a truncation test at 8 origins 2018-2026 (identical forecasts); input timing added to
   docs/PUBLICATION_LAGS.md (weekly quotes: backtest assumes every week of month o was public by the 15th, 73% were
   in 2025-26).
5. Ranges, production method on the joint forecast (pool of past misses from 2015, GRU alone before Jan 2017), 80% /
   90% coverage all years: 84 / 93% (1 month), 82 / 90% (3), 83 / 90% (6), slightly narrower than the GRU's. Oct 2024 to
   Aug 2026: 82 / 90%, 76 / 84%, 54 / 72% (GRU 82 / 88%, 72 / 84%, 64 / 80%); every 6-month miss there is below the
   range (forecast too high in the 2025 fall). Live forecasts now carry 80% and 90% ranges.
Known limits: one manual step (refreshing the analyst's workbook inputs monthly); his street-rate series after Jan 2025
comes from press quotes; 6-month ranges under-cover in a falling market (both models); fallback to the GRU alone where
he has no forecast.

## D-78. Owner decision: the joint forecast (GRU + Inflation Adjusted) is the FEWSNET production model

**Decision (owner, 2026-10-29).** Production moves from the GRU alone (D-77) to the joint forecast: our origin price x
the geometric mean of the two models' predicted changes, where the GRU is the D-77 model unchanged
(`configs/build3_monthly_fxdaily_gapfilled_pit_parity.yaml`, serving `outputs/production_monthly_parity_serving/`) and
Inflation Adjusted is the analyst's v4 model, his code unchanged in `vendor/analyst_v4/`, run "as published" (headline
inflation lagged one month) by `src/analyst_forecast.py` from his workbook's input tabs: feature model at 1 month,
import switch at 3 and 6. Combination, fallbacks and 80% / 90% ranges in `src/joint_forecast.py`. Basis: the production
checks above (D-45 PASS at every horizon; better than the GRU alone at every horizon, all years and 2024-26; the first
version to beat naive at 1 month in Oct 2024 to Aug 2026; truncation test passed; inputs public by the forecast date).
Accepted with the known limits recorded there: the 3-month two-period test misses by 0.7 points in 2019-24 (not
significant); 6-month ranges under-cover in a falling market; the analyst's workbook must be refreshed every month (one
manual step); the backtest assumes all of month o's weekly quotes were public by the 15th. Fallback: where the analyst's
model has no forecast for a market, the GRU alone is published and flagged. The GRU alone (D-77) becomes the reference
and stays in the monthly run as the joint forecast's first component. First joint forecast: from August 2026 prices,
`outputs/joint_forecast/predictions/2026-10-12.csv` (11 markets, with ranges).


**The analyst's remaining ideas inside the GRU (2026-10-29).** Each check is production GRU plus one change, same
pairs, `outputs/d77_checks/v4ideas/` (`summary.csv`, scorer `score_v4ideas.py`, configs `configs/_checks/`, signals
from `src/build_analyst_signals.py`, yellow panel from `src/build_yellow_panel.py`). Points vs naive against
production, 2019-24 / 2025-26 targets, at 1 / 3 / 6 months:
- His weekly signals with Kasuwa fallback, 30% hidden in training (wkhis): +15.2 / +4.7, +3.1 / -3.3, +2.2 / -5.0;
  passes at 1 month (all-years MAPE 8.30 -> 7.16%; 2024-26 8.16 -> 7.68%, p .03), better in 2025-26 than the FEWS
  NET-only version (+1.8). Inside the joint forecast it lowers 1-month error from 6.45 to 6.11% all years (p < .001,
  2019-24 +4.5 points) but adds nothing in 2025-26 (-0.0, p .99): the joint already gets weekly prices from his model.
- Import parity at the street rate (parpar, scored 26 Oct): passes at 1 month (+3.0 / +5.4); in the joint, +0.1 points.
- Price and parity volatility: 1 month +2.5 / +3.7 (passes; 2019-24 p .12), worse at 3 and 6; in the joint, +0.3.
- Maize/sorghum gap: 1 month +0.5 / +1.9, not significant (p .25 / .20); worse at 6 months 2019-24.
- Street-rate premium and alert: 6 months +1.1 / +3.4, not significant; 3 months -7.7 in 2019-24. Not kept.
- Fail at every horizon or in 2025-26: monthly retraining (about 0 at 1 and 3, -0.8 / -2.2 at 6), own seasonal pattern
  vs national (-4.5 at 1 month 2025-26), white/yellow gap, import-parity 24-month anchor (-15.5 / -13.1 at 6 months),
  duty-change flags, event flags (-4.8 / -5.2 / -5.1 in 2025-26), yellow maize as training data (+1.7 / +2.5 at 1
  and 3 months in 2019-24 but -10.4 / -8.9 / -7.1 in 2025-26).
Not adopted; production (D-78) unchanged. Candidate for a future GRU component: wkhis at 1 month (joint gain in
2019-24 only).


## D-79. The analyst's inputs become plain CSV files; no workbook in the monthly run (2026-10-30)

**Why.** The software team will not maintain an Excel workbook, and D-78 left one manual step: refreshing the
analyst's workbook tabs each month. His code (`vendor/analyst_v4/v2_models.py`, unchanged) only ever reads one bundle
of tables (`D_OVERRIDE`), which his `refit_feature_model_v4.py` builds from seven workbook tabs. So the bundle is now
kept as CSV files and rebuilt from them, and the workbook leaves the run path.

**What changed.**
- `src/analyst_inputs.py export` wrote the seven tabs, once, to `data/analyst_inputs/`: white price, observed flag,
  yellow price, sorghum (NGN per 100 kg, as his tab), macro (In_Macro B-K), weekly quotes with their source label,
  zones and zone bands, plus two files for what a person enters: `manual_monthly.csv` (headline_mom, food_mom, cpi,
  fx_parallel) and `kasuwa_weekly.csv` (the 115 Kasuwa quotes he uses where FEWS NET has no white quote that month).
  `load_inputs` rebuilds the identical bundle: `check` gives forecasts equal to the workbook's, max relative
  difference 0.0, as published and as in the workbook; `src/analyst_forecast.py --inputs data/analyst_inputs`
  reproduces the production `outputs/joint_forecast/analyst_forecasts.csv` exactly (4,837 forecasts), and the
  truncation test (`src/analyst_truncation_test.py --inputs`) still gives identical forecasts.
- `src/analyst_inputs_update.py` writes a month's rows from the sources: white price and observed flag from the data
  team's consolidated file (sheet `Data`, `1 - is_estimate`); yellow and sorghum from the FEWS NET monthly pull;
  weekly white and yellow from the FEWS NET weekly API (`src/fetch_fewsnet_weekly.py`, now with `--product yellow`),
  Kasuwa only where FEWS NET has no white quote; fx_official the CBN central-rate monthly mean; world maize, freight
  and duty from the import parity CSV; the four manual values from `manual_monthly.csv`. Rebuilding Jan-Aug 2026 from
  the sources (`--check`): white 88 of 88 cells equal, observed 88/88, macro columns the model uses 56/56, FEWS NET
  weekly quotes 471/471, yellow 36/40, sorghum 55/64 (his history mixes FEWS NET's monthly figure with the mean of
  weekly quotes for these two). Rebuilding those eight months into a copy and rerunning his model moves the Aug-2026
  forecasts by at most 0.21% (1 month), 0.07% (3) and 0.13% (6); medians about 0.01%. Without the Kasuwa file the
  moves reached 4.6%, which is why Kasuwa quotes are their own input.

**Not changed.** His code, the as-published inflation lag, the joint forecast and its ranges. `--workbook` is kept on
`src/analyst_forecast.py` and the truncation test to compare with any workbook he sends. Still manual each month:
NBS headline and food inflation and CPI, and the street naira rate (press BDC quotes since Jan 2025), entered as one
row of `manual_monthly.csv`; new Kasuwa quotes. When he changes his own inputs (new signals, new tabs), the CSV set
and `load_inputs` must follow; ask him to send changes as code or CSVs rather than a workbook.


**Range experiments from the distributions guide (2026-11-03).** Source: `Forecasting_Price_Distributions_Guide.docx`
(@Izzy, 2 Nov). Experiment only; production ranges unchanged. Script `src/range_experiments.py`, outputs
`outputs/range_experiments/` (`scores.csv`, `calibration.csv`, `forecast_rows.csv.gz`). Bins on the % change from the
origin price, fixed before testing: 1 month -5/-2/+2/+5%, 3 months -10/-3/+3/+10%, 6 months -15/-5/+5/+15% (the
edges that reproduce the guide's 6-month table). Test: shared production pairs, origins Jan 2019 on, FEWS NET observed
actuals (1,141 / 1,101 / 1,052 rows); every past miss used was known by the forecast date.
- The scorer reproduces the guide: his feature model at 1 month 1.30 log loss, 0.162 ranked probability score (RPS),
  75% inside the 80% range, width 19%; import switch at 3 and 6 months and all three no-view baselines also match. His
  "Inflation-adjusted" row is near his V5 model at 1 month but does not match at 3 and 6 (likely an older version).
- Route B (each model's forecast times its past misses). RPS skill vs no-view, all test years, 1 / 3 / 6 months: joint
  forecast with the production method (B0) +27 / +25 / +22%, the best at every horizon; GRU +13 / +22 / +20%;
  Inflation Adjusted +23 / +15 / +6% (6 months not significant, p .21). Joint B0 80% range holds 84 / 84 / 84% of
  actuals; calibration good at 1 and 3 months (stated 70%+ happened 83-86%).
- The guide's repairs do not help: last 3 years only (B1), recency weights (B2), volatility scaling (B3) and B2+B3
  all lower RPS skill on the joint forecast at 3 and 6 months over the test years; at 1 month B2 and B4 gain 0.4-0.5
  points (27.7 and 27.5 vs 27.1%) while 80% coverage falls from 84% to 79-81%. B1 / B2 / B4 drop 80% coverage to
  74-81% at every horizon. Volatility scaling lifts 6-month coverage in 2025-26 from 50% to 62% but widens the range from 84% to 131% of
  the forecast. The 2025-26 shortfall is bias, not width: at 3 and 6 months every miss is below the range (25% and
  50% of actuals below, 0% above).
- Route A (the GRU with a 5-bin head, cross-entropy, same walk-forward; `configs/_checks/range_bins_gru.yaml`,
  `outputs/range_experiments/route_a/`): RPS skill +2 / +5 / +4% (1 and 6 months not significant), far below the same
  GRU wrapped in its own misses (+13 / +22 / +20%). Over-confident: the walk-forward temperature settles at 1.6 / 2.2 /
  2.3 (3.0, the top of the grid, at many 6-month origins); with it, +3 / +4 / -1%. Not pursued.
Outcome: keep the production range method; bin probabilities can be added to the published forecast from the same
past misses (they reproduce the published 80% ranges exactly). The open problem is the bias in falling markets.

**Sep and Oct 2026 by proxy, and do the error rates hold up? (owner request, 2026-11-04).** FEWS NET had released
nothing after Aug 2026 by 4 Nov (API checked: 0 markets for Sep or Oct). Owner: read the two export dates after 4 Nov
(2026-12-10, 2026-11-10) as 12 and 11 Oct, and the Lashe Money 37,000 per 370 kg row as 370/kg on a 100 kg bag.
- Inputs: `20261104_Kasuwa_WhiteMaize_Collector_2025-12_2026-10_v1.xlsx` (Downloads; the Jan-Sep collector file plus
  the 4 Nov export, corrections in its `note` column). `data/analyst_inputs/kasuwa_weekly.csv` gains 16 Sep-Oct quotes
  (Gombe Biliri/Kumo, Gujungu Hadejia, Giwa; backup in `data/analyst_inputs/_backup/`); every earlier row matched the
  collector file exactly, and the analyst's forecasts are unchanged (his inputs stop at Aug). CBN daily rate refreshed
  to 3 Nov (`data/external/20261104_CBN_..._2026-11_v1.csv`; CBN revised one past value, 12 Dec 2023, 848.78 -> 853.28).
- `src/build_gapfilled_panel.py --extra-standins` (off by default; the default build still reproduces v3 exactly):
  Kano, Dawanau <- AFEX Dawanau, Kaura Namoda <- AFEX Talata Mafara, Damaturu <- collector Potiskum, level-adjusted by
  the usual prior-overlap ratio, and only for months after FEWS NET's last release. Allowed earlier, AFEX Dawanau would
  replace Kano's Feb-Mar 2025 interpolation (679 -> 680) with 531 and 515. Panel v8
  (`20261104_FEWSNET_Maize_Monthly_GapFilled_Panel_v8.xlsx`) = v3 + AFEX maize v3 + AFEX chat to 30 Oct (old crop
  only) + the collector file + these stand-ins, through Oct 2026. Through Aug it differs from v3 in 15 cells, all the
  AFEX corrections already in v5/v6 (e.g. Saminaka Oct 2024 465 -> 587, the old-crop fix). Sep has 9 markets, Oct 8;
  Maiduguri, Ibadan, Lagos, Gwandu, Gombe, Gujungu have no value (Mubi none in Oct).
- GRU rerun, no retraining (production checkpoint cut 2026-06-01, copied into `outputs/proxy_20261104/`): control run
  reproduces the 12 Oct production file exactly. Origins Sep and Oct 2026 on v8 (Oct parity = Sep carried forward,
  `..._OctIsSepCarriedForward_v1.csv`); origins Jun and Jul 2026 on v3 cut at the origin, for 3-month forecasts of Sep
  and Oct (the cut-2026-06-01 checkpoint is point-in-time for origins Jun on; the checkpoint for Mar-Apr origins was
  not saved, so 6 months is the analyst's model only).
- Scored (`src/proxy_sepoct_check.py`, `outputs/proxy_20261104/sepoct_summary.csv`, `sepoct_rows.csv`) against the
  proxies, n = 8-9 per set. Headline MAPE, proxy actuals as in v8: issued Aug -> Sep joint 6.8% (backtest 2025-26 6.6%),
  naive 6.0%, 9 of 9 inside the 80% range; Jun -> Sep 3 months joint 10.6% (backtest 16.8%), naive 7.2%; Jul -> Oct 3
  months joint 22.6%, naive 13.7%, 5 of 8 inside, 3 above; analyst 6 months 13.1% (Sep) and 26.0% (Oct) against his
  backtest 28.2%; GRU from the proxied Sep origin to Oct 10.5% (backtest 8.0%), naive 7.2%. Every set under-forecasts
  (bias -5 to -26%): the models expected the usual post-harvest fall; the proxies show prices rising into October.
- The measuring stick is uncertain at harvest. In past Sep-Oct months FEWS NET sat further below AFEX than in other
  months (Dandume 0.81 against 0.96, 8 months; Saminaka 0.83 against 0.95, 5 months), so v8's AFEX-based Sep-Oct values
  are probably about 15% high. With harvest-month ratios: issued Aug -> Sep 9.5% (naive 9.0%), 6 of 9 inside;
  Jul -> Oct 19.8%, 7 of 8 inside; Sep -> Oct GRU 7.7% (naive 5.0%). FEWS NET's own Aug -> Oct median move was
  -16% to -37% in 2016-18, 2020-21 and 2023 (+9% in 2019, +2% in 2022), so a rise in Oct 2026 would be unusual.
Outcome: 1-month error holds at about the backtest level; 3 months from July misses low by about 20%, beyond the
backtest, but the proxy level in harvest months is uncertain by about as much as the errors. Not a verdict until FEWS
NET releases Sep and Oct. Production unchanged; the Oct-origin GRU forecasts (`gru_origin_202610_forecasts_with_ranges.csv`)
sit 15-30% above production's Nov forecasts because the Oct proxy prices are high.

**Follow-up the same day: harvest ratio applied, and FEWS NET's weekly September figures.** At the owner's request the
AFEX fills were re-levelled with the harvest-month ratio (`src/build_gapfilled_panel.py --harvest-ratio`: an AFEX fill in
Sep or Oct uses the median FEWS NET / AFEX ratio over prior Sep-Oct overlaps, at least 5, point in time). Panel v9
(`20261104_FEWSNET_Maize_Monthly_GapFilled_Panel_v9_HarvestRatio.xlsx`) differs from v8 in 13 cells: Dandume, Kano,
Kaura Namoda and Saminaka in Sep-Oct 2026, plus Dandume Oct 2024 and Oct 2025 and Saminaka Oct 2024, Sep 2025 and Oct 2025
(history, not read by the Sep and Oct origins' 6-month input windows). The GRU was rerun from Sep and Oct on v9
(`outputs/proxy_20261104/gru_serving_origin_2026{09,10}_v9harvest/`); Sep -> Oct scored 11.7% on v9 against 10.5% on v8.

FEWS NET's weekly series (`src/fetch_fewsnet_weekly.py`, 4 Nov) already holds Sep 2026 for 8 markets (Biu, Damaturu,
Dandume, Ibadan, Kaura Namoda, Maiduguri, Mubi, Potiskum; not Kano). Its monthly mean equalled the published monthly value
in 1,791 of 1,791 market-months from 2015 to Jun 2026 (Jul-Aug 2026 within 2.6%, Dandume Aug 6.4%), so it is a close,
provisional stand-in for the monthly release. Scored on it (`src/proxy_rescore.py`, `outputs/proxy_20261104/rescore_*.csv`):
issued Aug -> Sep joint 4.7% (do-nothing 4.6%, 8 of 8 inside the 80% range; backtest 6.6%); Jun -> Sep joint 6.3% (do-nothing
2.3%; backtest 16.8%); analyst Mar -> Sep 13.2% (do-nothing 20.1%; backtest 28.2%). Every set still under-forecasts (bias
-4.7% to -13.2%). Against FEWS NET, the v8 proxies were off by -11.0% (Mubi) to +8.8% (Kaura Namoda); the harvest ratio
moved Dandume from +3.8% to -12.6% and Kaura Namoda from +8.8% to +11.6%, i.e. further away in September. Outcome: on
FEWS NET's own numbers the September error rates hold; the poor proxy-based September scores came from the proxies.
October is still scored only on proxies, which missed FEWS NET by up to 11% in September, so the October results are not a
verdict. Recommendation (owner to decide): keep v8 as the reference panel and do not adopt the harvest ratio.

**Owner decision (2026-11-04): keep panel v8, drop the harvest ratio.** v8 stays the reference panel for the proxy check
and any Sep-Oct 2026 runs. `--harvest-ratio` stays in `src/build_gapfilled_panel.py`, off by default, only so the v9 check
above can be reproduced; it is not used in any run from here on.

**Joint forecast from the Sep and Oct proxy origins (same day).** The analyst's model was run on a copy of his inputs
extended to Sep and Oct 2026 (`src/proxy_analyst_inputs.py` -> `outputs/proxy_20261104/analyst/inputs_v8/`; production
`data/analyst_inputs/` untouched; his forecasts for every earlier origin reproduce production exactly, 4,837 rows). New
inputs: v8 Sep/Oct prices as his white price (white_observed 0); FEWS NET weekly white quotes for Sep plus Kasuwa where
FEWS NET has none; NBS Sep 2026 CPI (headline m-o-m 0.06, food -1.55; NBS rebased to 2024 = 100 with this report, so Sep
CPI is chained from Aug and Oct left blank, which no 2026 forecast reads); street naira ESTIMATED from press BDC quotes,
his post-Jan-2025 method (Sep 1395, Oct 1377; owner to confirm); CBN official monthly mean; import parity Sep as NADIH
published it, Oct = Sep carried forward; no yellow (FEWS NET weekly yellow ends 26 Aug) or sorghum for Sep-Oct.
Sep -> Oct, 1 month, on v8 actuals (8 markets): joint 8.9%, analyst 8.9%, GRU 10.5%, do-nothing 7.2%; bias -8.8%; 7 of 8
inside the 80% range (`outputs/proxy_20261104/analyst/joint_sep_oct_origins_v8.csv`). Oct-origin joint forecasts for
Nov 2026 are within -2.5% to +7.9% of the Oct proxy price.

Import parity, two open points: (1) no Oct row exists (the NADIH sheet ends Sep; IMF's Oct maize price was not yet on FRED
on 4 Nov), so every Oct-origin run carries Sep forward; (2) NADIH's world maize price for Sep (208.7 USD/t) and Aug (224.0)
differ from IMF via FRED (PMAIZMTUSDM, fetched 4 Nov: 236.9 and 221.3), while Apr-Jul match FRED exactly. At FRED's Sep
value the Sep parity would be about 387 NGN/kg instead of 350 (+11%). Not changed here; to be confirmed with NADIH.

**Owner decision (2026-11-04): use FRED's Sep world maize price; rerun.** Parity file
`data/external/20261104_NADIH_ImportParity_Maize_Monthly_2006-01_2026-10_SepFobFRED_OctCarried_v1.csv`: Sep fob 236.92
USD/t (IMF via FRED, PMAIZMTUSDM) instead of NADIH's 208.7, parity 387.4 NGN/kg instead of 349.9; Oct = Sep carried
forward; every other month unchanged. Reruns: GRU `outputs/proxy_20261104/gru_serving_origin_2026{09,10}_fredparity/`,
analyst `outputs/proxy_20261104/analyst/inputs_v8_fredparity/` (`src/proxy_analyst_inputs.py --parity`), joint
`outputs/proxy_20261104/analyst/joint_sep_oct_origins_v8_fredparity.csv`. Sep -> Oct on v8 (8 markets): joint 8.2% (was
8.9%), analyst 8.4% (8.9%), GRU 9.7% (10.5%), do-nothing 7.2%; bias -7.9%; 7 of 8 inside the 80% range. Oct origin: the
higher parity switches the analyst's import window OFF (it was ON at NADIH's price: Nigerian maize above landed import
cost while duty-free), so his 3- and 6-month forecasts rise a median 18% and 33% and the joint 10% and 17%; the 1-month
forecasts move about 1%. The Oct-origin 3- and 6-month forecasts therefore hinge on the parity, and Oct's parity is still
Sep's carried forward. Aug's NADIH value (224.0 against FRED 221.3) was left as is.

**6-month GRU forecasts for Sep and Oct 2026 (owner request, 2026-11-04).** The GRU was retrained point in time with the
production config at cuts 2026-04-01 and 2026-05-01 (`src/run.py --cuts 2015-09-01 2026-0M-01 --save-latest-cut-models
--require-horizons 1`; 1,331 training windows each; `outputs/proxy_20261104/gru_cut_20260{4,5}01/`) and forecast from the
production panel cut at Mar and Apr 2026 (`--max-staleness-months 12`, since those origins are now over 6 months old).
Joint = production combination with the analyst's forecasts for the same origins; ranges by the production method.
Scores (`outputs/proxy_20261104/h6_joint_scores.csv`): Mar -> Sep on FEWS NET weekly (8 markets) joint 11.2% MAPE / 40.4
NGN/kg MAE, GRU 10.3%, analyst 13.2%, do-nothing 20.1%, direction 8 of 8, 8 of 8 inside the 80% range, bias -11.2%;
backtest 6-month joint 2025-26 26.4%. Apr -> Oct on v8 proxies (8 markets) joint 23.9%, GRU 21.5%, analyst 26.0%,
do-nothing 22.8%, bias -23.9%, 8 of 8 inside the range.

**FEWS NET weekly feeder (owner request, 2026-11-04).** Why it was missed: the monthly run, the release monitor
(`src/fewsnet_monitor.py`) and the D-77 setup all read FEWS NET's monthly series only; the weekly quotes come from a
separate per-dataseries query (`schedule=Weekly`) and reach the API about 4 days after each week (Sep 2026 complete for
8 markets on 4 Oct), while the monthly series still had no Sep on 4 Nov. Our 12 Oct forecast could have started from Sep.
`src/fewsnet_weekly_feeder.py` turns the weekly quotes into a month value that keeps averaging as weeks arrive, with weeks
in / expected (Wednesdays) and status complete / closed_with_gaps / partial; checked against the published monthly
values, 98% of 1,901 complete months match within 0.5% (Aug 2026 is among the exceptions: Dandume weekly 330.5 against
monthly 310.5). `src/build_gapfilled_panel.py --fews-weekly-feed` uses it for months after the last monthly release,
ahead of every proxy; off by default, and the default build still reproduces v3 exactly. Panel v10
(`20261104_FEWSNET_Maize_Monthly_GapFilled_Panel_v10_WeeklyFeed.xlsx`) = v8 + the feed: Sep 2026 for Biu, Damaturu,
Dandume, Ibadan, Kaura Namoda, Maiduguri, Mubi, Potiskum from FEWS NET weekly (6 proxies replaced, 2 markets added);
Oct unchanged (no Oct weeks yet). RUNBOOK step 0 added. Six markets have had no weekly series since Jan 2025 and still
need proxies. Not yet decided: forecast timing (official forecast once the month is complete versus mid-month
provisional runs) and the analyst's inputs (his white price comes from the data team's consolidated file).

**Sep-origin GRU and joint rerun on panel v10 (owner request, 2026-11-04).** Monthly panel
`data/panel_monthly_gapfilled_pit_v10_202609.parquet`; GRU `outputs/proxy_20261104/gru_serving_origin_202609_v10/`
(production checkpoint, FRED Sep parity); analyst `outputs/proxy_20261104/analyst/inputs_v10/` (`--panel` v10; FEWS NET
weekly cells flagged observed), earlier origins unchanged; joint `outputs/proxy_20261104/analyst/joint_sep_origin_v10.csv`.
11 markets now forecast from Sep (Ibadan and Maiduguri added; 8 start from FEWS NET's own Sep price). Sep -> Oct against the
unadjusted Oct proxies (8 markets): joint 9.4% (v8-origin run 8.2%), GRU 11.7%, analyst 8.2%, do-nothing 8.4%, bias
-9.4%, direction 1 of 8. This mixes FEWS NET-level starting prices with proxy-level actuals (the Sep proxies sat above
FEWS NET); against Oct proxies re-levelled by each market's Sep FEWS NET / proxy ratio (5 markets) the joint is 8.7%,
against 8.9% for the v8-origin run on the same 5 markets. October needs FEWS NET's own numbers before any verdict.

**Correction (2026-11-04, later): FEWS NET published Sep 2026 monthly on 4 Oct; our check was wrong.** A single
country-wide API request spanning Jun-Sep 2026 returns Jun, Jul and Aug only (891 records) and silently drops Sep; each
month requested on its own is complete. `src/fewsnet_monitor.py` and the 4 Nov "0 markets for Sep" check used such a
multi-month window, so every statement above that FEWS NET had not released Sep, or that its monthly series lagged the
weekly one, is wrong: Sep monthly wholesale white maize is out for 9 markets (Biu 310.16, Damaturu 349.60, Dandume 318.60,
Ibadan 450.00, Kano 368.00, Kaura Namoda 346.40, Maiduguri 350.00, Mubi 326.40, Potiskum 372.00 NGN/kg), status_changed
4 Oct 2026, the same day as the last weekly quote, and equal to the weekly means. So the Sep scores "on FEWS NET weekly"
above are on FEWS NET's published values, plus Kano (368.00, against v8 proxy 362.34). Our 12 Oct forecast could have
used Sep as its origin. Fixed: the monitor now requests one month at a time; feeder docstring and RUNBOOK step 0
corrected. `src/fetch_fewsnet_weekly.py` queries one dataseries over its full history and is not affected. Oct 2026: no
FEWS NET record for Nigeria in any product, monthly or weekly, as of 4 Nov (single-month request).

**Panel v11 (2026-11-04): FEWS NET Sep 2026 as observed.** `src/build_gapfilled_panel.py --fews-monthly-extra` adds FEWS NET
monthly values published after the API export the panel reads; v11 = v8 + Sep 2026 for 9 markets
(`data/external/20261104_FEWSNET_API_Nigeria_WhiteWholesale_Monthly_2026-09_v1.csv`, published 4 Oct) flagged observed.
Sep now enters the point-in-time level ratios of the Oct fills, which moved by at most 1.1% (Biu 330.69 -> 326.99). Sep
proxies remain only for Giwa and Saminaka; Oct is all proxy. Colour-coded workbook:
`20261104_FEWSNET_Maize_Monthly_GapFilled_Panel_v11_SepFEWSNET.xlsx`. Next check of FEWS NET for Oct: 5 Nov 2026.

**Correction to the correction (2026-11-05): the cause of the 4 Nov miss is not confirmed.** On 5 Nov the same
country-wide Jun-Sep 2026 request returned all four months (1,188 rows, 297 per month), so a multi-month request does
not always drop the latest month, and there is no row cap. The API sends `Cache-Control: max-age=900, private`; Python's
urllib keeps no cache, so a client cache does not explain it either. What stands: on 4 Nov that request returned 891 rows
without Sep, and Sep had been published on 4 Oct. `src/fewsnet_monitor.py` now (1) requests each month on its own with a
cache-busting parameter, which the API accepts and ignores, and (2) repeats the multi-month request and shows a red
warning if its row count differs from the per-month total. October 2026 check, 5 Nov 08:56: no Nigeria records of any
product, monthly or weekly; the last weekly white maize quote is 30 Sep.

**FEWS NET revision check, full history (2026-11-06).** `src/fewsnet_revision_check.py` re-pulled Nigeria Oct 2004 to
Oct 2026, one month per request with a cache-busting parameter (265 requests; raw rows in
`data/external/20261106_FEWSNET_API_Nigeria_AllRows_Monthly_2004-10_2026-10_v1.parquet`), and compared them with the
export the production panel reads (`20261012_FEWSNET_API_Nigeria_MarketPrices_2003-10_2026-08_v2.xlsx`). Results in
`outputs/fewsnet_revisions_20261106/`:
- White maize wholesale: 2,273 market-months unchanged; 14 revised, all Jul and Aug 2026 (Dandume Aug 310.50 -> 330.50,
  +6.4%; Kano Aug 380 -> 370, -2.6%; Damaturu Aug 350.00 -> 341.50; the rest within 2.5%); 9 added (Sep 2026). Before
  2026, 14 cells differ by 0.01 NGN/kg at most, which is rounding (tolerance set to 0.011), not revision.
- Diesel retail: 18 revised, all Jul and Aug 2026 (Potiskum Aug 2,200 -> 2,050, -6.8%; Damaturu Aug 1,831 -> 1,728,
  -5.6%; Biu Jul 1,910.2 -> 1,988.2, +4.1%); 9 added (Sep 2026). The GRU reads diesel, so its inputs moved too.
- Eight months return no rows (Oct and Nov 2024, Feb, May, Jun, Jul and Oct 2025, Oct 2026); all but Oct 2026 are empty
  in our export too (no collection), so nothing was dropped.
- The revised rows still carry status_changed 4 Aug (Jul) and 30 Aug (Aug) 2026, before our 5 Oct pull, and the CSV
  endpoint now returns the same revised values as the JSON one. So FEWS NET edited these values in place after 5 Oct
  without changing the record's dates: a revision can only be found by comparing values. RUNBOOK step 0 now re-checks
  the last six months every run.
Not yet done: rebuilding the production panel with the revised Jul and Aug values and re-scoring the Jul and Aug 2026
targets; this goes with the owner's decision on which panel production uses (v3 to Aug, or v11 with Sep). The 12 Oct
production forecast started Dandume from 310.50 against FEWS NET's revised 330.50.

**Production panel rebuilt with FEWS NET's revised Jul and Aug 2026 (owner request, 2026-11-06).** Inputs:
`Downloads/20261106_FEWSNET_API_Nigeria_MarketPrices_2003-10_2026-08_v3.xlsx` (the 12 Oct v2 export with the 14 white
maize and 18 diesel Jul/Aug 2026 cells replaced; sheet revisions_20261106) and
`data/panel_weekly_oos2026_fewsdiesel_rev20261106.parquet` (the weekly drivers with Jul/Aug 2026 diesel scaled by
FEWS NET's revision; 81 weekly rows; the stored diesel is FEWS NET x a fixed per-market splice ratio, checked constant,
so the scaling is exact). New options: `build_gapfilled_panel.py --fews-export`, `build_monthly_gapfilled.py
--weekly-drivers`; both default to the old inputs, and the default builds still reproduce panel v3 and the production
monthly panel and grid exactly. Gap-filled workbook v12
(`Downloads/20261106_FEWSNET_Maize_Monthly_GapFilled_Panel_v12_RevisedJulAug.xlsx`, same options as v3): 14 cells differ
from v3, all observed Jul/Aug prices; no fill moved. Monthly panel vs production: price and target_price 14 cells,
upstream_price 20, diesel 9 (Aug row only; drivers lag one month), grid actual 42 rows, naive 7 (Jul origins); grid
still 5,068 rows. Installed as `data/panel_monthly_gapfilled_pit.parquet` and `data/monthly_grid_gapfilled_pit.parquet`;
the 12 Oct files kept as `data/*_pit_v3_20261012.*`. Still through Aug 2026 (Sep not added; that is the separate panel
decision). Re-score of the joint backtest on the revised actuals, forecasts as issued
(`outputs/joint_forecast/backtest/20261106_raw_errors_mae_mape_vs_naive_revisedJulAug.csv`): every figure moves by
0.5 NGN/kg MAE or less, except 2026 Jan-Aug: analyst 1-month MAE 14.1 -> 14.7, joint 6-month MAE 46.4 -> 45.9.
Not rerun: the d75 evaluation outputs and the 12 Oct production forecast (kept as issued).

**September-origin forecast rerun on the corrected panel (owner request, 2026-11-06).** Panel v13
(`Downloads/20261106_FEWSNET_Maize_Monthly_GapFilled_Panel_v13_SepFEWSNET_RevisedJulAug.xlsx`) = v11's options with the
revised FEWS NET export (`--fews-export ..._v3.xlsx`), built --through 2026-09. The Kasuwa collector file v11 used
(`20261104_Kasuwa_WhiteMaize_Collector_2025-12_2026-10_v1.xlsx`) and its October source CSV are no longer on this
machine; v13 reads `Price Data From January Till Date.xlsx` directly (the same quotes to 28 Sep). Check: every cell to Sep
2026 equals v11 except the 14 revised Jul/Aug prices. Monthly panel `data/panel_monthly_gapfilled_pit_v13_202609.parquet`
(revised weekly drivers). GRU: production checkpoint (cut 2026-06-01) with FRED Sep import parity
(`outputs/sep_origin_20261106/gru_serving/`); analyst: his model on proxy inputs with the v13 Sep prices, FRED Sep
parity, street naira 1,395 (estimate, not yet confirmed by the owner). Result:
`outputs/sep_origin_20261106/20261106_FEWSNET_JointForecast_OriginSep2026_v1.csv` (11 markets, 1/3/6 months, 80% and 90%
ranges, production method). Against the 4 Nov run on uncorrected Jul/Aug (panel v10): every joint forecast within
1.2% (largest Biu 6 months, 304.0 -> 300.4). Not published; production files unchanged.

**Per-market ranges (owner hypothesis, 2026-11-06): calmer markets should get calmer ranges.** `src/range_per_market.py`,
results in `outputs/range_per_market_20261106/`. Same joint misses as production, revised Jul/Aug actuals, walk-forward
(misses with target at or before the origin), targets Jan 2019 to Aug 2026 (1,154 / 1,140 / 1,130). Settings fixed before
the run (own-market minimum 24 misses; shrinkage weight 24). Interval score: width plus 2/alpha x the distance outside,
% of actual, lower is better; t = Newey-West on target-month means.
- The pooled range is too wide for calm markets and too narrow for volatile ones at 1 month: price inside the 80% range
  89.9% for the calmer half of markets against 77.7% for the more volatile half (Ibadan 95.5%, Lagos 95.7%, Potiskum
  91.7%; Saminaka 71.4%, Biu 73.8%). Smaller at 3 months (87.8% / 81.6%) and 6 months (87.5% / 82.4%).
- Own-market ranges at 1 month: interval score 3.2% better (t -3.7), inside 81.9% (pooled 84.1%), median width 24.1%
  (25.0%), market coverage gap from 80% halves (7.6 to 4.2 points); calm half width 25.0% -> 20.8% with 82.1% inside;
  volatile half 25.0% -> 28.0% with 81.7% inside. Also better in Oct 2024 to Aug 2026 (5.9%, t -2.4). Scaled-by-misses
  1.9% better (t -4.8); scaled-by-price-volatility 1.7% (t -3.1).
- At 3 months no method beats pooled (own -0.1%, t -0.1); at 6 months all are worse (own +2.0%; scaled-by-misses +1.1%,
  t 3.5). Over longer horizons nationwide moves dominate and one market's ~100 misses are too few to beat the pool.
- The pooled 80% range held 84-89% of the time in 2019-24 at every horizon, so it is somewhat wide in normal years; in
  Oct 2024 to Aug 2026 it held 54% at 6 months (prices below it), and no per-market method changes that.
Proposed (not adopted, owner's decision): own-market ranges at 1 month, pooled at 3 and 6 months. Example from Sep 2026
prices, 1-month 80% width: Ibadan 24.6% -> 17.6%, Potiskum 18.6%, Maiduguri 19.7%; Saminaka 31.1%, Biu 29.3%.

**Calm-period vs shock-period ranges (owner hypothesis, 2026-11-06).** `src/range_regimes.py`, results in
`outputs/range_regimes_20261106/`. One range for calm months and one for shock months, each from past misses whose
origin was in the same regime (at least 60, else pooled); then layered per market (own-market range stretched by the
regime ratio; or same-regime misses scaled to the market's miss size). Regime at the origin, point-in-time; settings fixed
before the run: SHOCK = above the 75th percentile, up to the origin, of (price) the root mean square of all markets'
1-month log price changes over the last 3 months, or (fx) the absolute 3-month change in the CBN central rate.
Shock months with the full-history threshold: price 27 of 96 since Oct 2018 (mid-2020 to Jan 2021, late 2021, Jun 2023
to Mar 2024, Jun-Aug 2024, Aug-Oct 2025); fx 34 of 96 (2020, mid-2021, late 2022, mid-2023 to Nov 2024, ...). Point-in-
time shares of test forecasts: price 33-35%, fx 48-51%. Targets Jan 2019 to Aug 2026.
- Pooled coverage does differ by regime at 1 month: 86.1% inside in calm months vs 79.5% in shock months (price), 90.0% vs
  78.2% (fx). At 3 and 6 months it reverses for price shocks (83.5% vs 88.2%; 81.0% vs 94.3%): after a price shock the
  next 3 to 6 months are not more volatile than usual.
- On its own the regime range does not help: 1 month price -0.8% interval score (t -0.5), fx +0.7% (t 0.6); 3 months
  +6.6% (price) and +4.7% (fx, t 2.5) worse; 6 months +3.8% and +13.9% (fx, t 2.0) worse.
- Layered per market: 1 month price -3.5% (t -1.7), fx -2.5% (t -2.0), against -3.1% (t -3.5) for per-market alone, so
  no gain over per-market alone and less reliable; worse at 3 and 6 months (+4% to +15%). In Oct 2024 to Aug 2026 the
  layered version is better at 1 month (price -8.0%, t -3.1; fx -7.0%) but worse at 6 months (fx +27.6%).
Conclusion: not adopted; the per-market range at 1 month (entry above) remains the best change found.

## D-80. Per-market ranges at 1 month in production (owner decision, 2026-11-06)

**Decision.** `src/joint_forecast.py live` sets the 1-month 80% and 90% ranges from the market's OWN past joint misses
(`range_quantiles`, at least 24, else pooled); 3- and 6-month ranges stay pooled over markets. Evidence: the per-market
range entry above (`src/range_per_market.py`): interval score 3.2% better at 1 month (t -3.7), no gain at 3 months,
worse at 6. Past misses are now scored on the production grid's actuals (`revised_actuals`, so FEWS NET's later
revisions count). Output gains `range_method` per row. `src/joint_production_checks.py` uses the same rule and also
reports the old pooled rule ("joint pooled"); previous checks kept in `outputs/joint_forecast/production_checks_20261029/`.

**Checks (joint, 1 month, origins Jan 2017 to Jul 2026).** 80% range: inside 81.7% (pooled 83.9%), median width 25.6%
(25.5%); Oct 2024 to Aug 2026 82.9% (81.5%). 90%: 92.6% (93.2%); Oct 2024 to Aug 2026 94.5% (89.7%). 3 and 6 months
identical to before; "joint pooled" reproduces the 29 Oct checks exactly. In 2023-24 (targets) the 1-month 80% range
held 72.4% per-market against 74.9% pooled, with most misses above the range (prices rising), so per-market is not better
in that period; it is over all years and in Oct 2024 to Aug 2026.

**First use.** The forecast from Sep 2026 prices (`outputs/sep_origin_20261106/20261106_FEWSNET_JointForecast_OriginSep2026_v2.csv`,
not yet published: street naira and import parity still to confirm): forecasts and 3/6-month ranges identical to v1;
1-month 80% widths from 24.6% for every market to 17.6% (Ibadan) through 31.1% (Saminaka).

**Note received the same day** (suggestions passed on by the owner), checked against the record:
- "Build the per-market scale factor D-24 says was never added": D-24 is the retired split-conformal method of
  `src/intervals.py` (weekly models, decommissioned 2026-09-28). For the current ranges it has now been built and tested
  three ways (own-market misses; pooled misses scaled to each market's miss size; scaled to each market's price
  volatility); adopted at 1 month above.
- "Change the default 60/40 split so recent years help set the ranges, then re-check 2023-24": the 60/40 calibration /
  test split is D-24's; the production ranges (D-78) use every miss known by each forecast date, so 2023-24 and 2025-26
  already set them. Weighting recent misses more was tested on 3 Nov (last 3 years only; 2-year half-life): narrower,
  less accurate at 3 and 6 months. 2023-24 re-checked above.
- "The 90% range for Damaturu at 6 months goes as low as NGN 57/kg": not the production range. Damaturu's 6-month 90%
  floor is 220.3 in the 12 Oct forecast and 237.5 from Sep 2026 prices; production ranges are multiplicative, so they
  cannot fall near zero. D-24's symmetric interval (forecast +/- qhat x origin price, 6-month 90% qhat 0.57 to 0.77)
  gives 69 to 139 from today's Damaturu price, so the figure most likely comes from that retired method. Showing only
  the 80% range is the owner's call; the 90% range holds 90-93% of the time in the checks.

**Production data refresh for the forecast from Sep 2026 prices (owner request, 2026-11-06: "all moving parts up to
date").** Staleness audit of every GRU input, then:
- **Prices.** Production panel = gap-filled v13 (v11 options + FEWS NET's revised Jul/Aug; Sep observed for 9 markets,
  Giwa and Saminaka filled), through Sep 2026. FEWS NET had no Oct data in any product at 09:32 on 6 Nov. Previous
  production files kept as `data/*_pit_v12_20261106.*` (v12, to Aug). Against v12: 15 earlier filled prices differ (the
  owner-accepted v8 AFEX corrections and stand-ins), training targets identical.
- **Grid.** `build_monthly_gapfilled.py` had the last origin fixed at Jul 2026; it now follows `--last-month` (last origin
  = the month before), so Aug 2026 origins are scored (9 one-month rows). Default build unchanged (checked equal to the
  12 Oct grid).
- **Rainfall and NDVI** were 4-5 months stale in production (rainfall to 17 Jun, NDVI to 20 May 2026, carried forward
  since). WFP CHIRPS (rfh) and MODIS NDVI (vim), state level, from HDX (updated 3 Nov; the files were read in the
  browser pane because HDX answers scripted downloads with HTTP 202 and no body; 999 rainfall and 555 NDVI values, sums
  checked against the browser): `data/external/hdx_20261106/`. Rainfall Jan-1 Jun 2026 replaced (our copy held CHIRPS
  preliminary values; HDX now final; 2022-25 identical to the decimal); new dekads to 21 Sep (final; Oct preliminary,
  not used). NDVI: history kept to 11 May (later vintages differ by about 0.004 from smoothing), new dekads 21 May to
  11 Oct. `climate_assignment.py` (Maize-Forecasting repo, run on a scratch copy) reproduces every pre-2026 weekly value
  exactly. New weekly drivers: `data/panel_weekly_oos2026_fewsdiesel_v20261106.parquet` (+ `.log.json`).
- **Diesel.** FEWS NET Sep 2026 retail diesel (published 4 Oct) added for its 9 markets with each market's fixed splice
  ratio (Dandume 1,745 -> 2,040, Damaturu 1,728 -> 1,944 NGN/litre in FEWS NET terms). The other 7 markets' diesel has
  been carried forward since the NBS state series ended in Sep 2024; no newer source (known limit).
- **CBN daily rate** to 5 Nov 2026 (`20261106_CBN_API_..._2026-11_v1.csv`); one historical value changed (12 Dec 2023
  central 848.78 -> 853.28). Production config points to it.
- **Import parity.** NADIH's fob equals FRED's IMF maize price in 247 of 249 months; Aug and Sep 2026 differed (NADIH
  provisional 224.0 and 208.7, FRED 221.30 and 236.92). Aug/Sep replaced with FRED, NADIH freight, rate and duty kept:
  `20261106_NADIH_ImportParity_..._AugSepFobFRED_v1.csv`; Sep parity 349.93 -> 387.37 NGN/kg. Production config points to
  it. FRED had no Oct value on 6 Nov.
- **GRU retrain due** (3-month cadence; serving cut 2026-06-01). `run.py --serving-cut YYYY-MM-DD` (new, needs
  --save-latest-cut-models) fits one extra, final cut for live forecasting although no scored origin follows it yet
  (Sep's 1-month actual is unpublished), using only windows whose last target is before the cut; every other cut is
  unchanged. Retrain to `outputs/production_monthly_parity_serving_20261106/` (cut 2026-09-01) and backtests to
  `outputs/d75_monthly_parity_pit_20261106/h{1,3,6}` on the refreshed data; results in the next entry.

**GRU retrain, analyst update and recreation pack v4 (2026-11-06).**
- GRU: serving cut 2026-09-01 (1,361 training windows; cut 2026-06-01 had 1,346) installed as
  `outputs/production_monthly_parity_serving/` (previous kept as `..._cut20260601/`); backtests rerun on the refreshed
  data installed as `outputs/d75_monthly_parity_pit/` (previous as `..._20261012/`). On the same forecasts the backtest
  error is unchanged (MAPE 8.31 / 16.02 / 22.27 against 8.31 / 16.01 / 22.27). Some old forecasts moved by up to 3% (one
  seed) with identical training sets: CPU training is not bit-for-bit repeatable (best validation loss differs in 72 of
  308 seed fits, the stopping epoch in 3); medians barely move. Forecast from Sep 2026 prices against this morning's
  run (cut 2026-06-01, stale climate): -1.1% / +2.7% / +11.4% median at 1 / 3 / 6 months; decomposed with the old
  model on the new inputs, almost all is the climate refresh (-1.9% / +1.2% / +9.6%), FX and parity 0.0%, the retrain
  about +1%.
- Analyst: the owner confirmed (6 Nov) the four staged items: street naira Sep 1,395; NBS Sep headline +0.06%, food
  -1.55%; white maize prices from the production panel instead of the data team's consolidated file (whose 15 Oct copy
  held old Sep stand-ins and pre-revision Jul/Aug); world maize Aug/Sep from FRED. `data/analyst_inputs/` replaced by
  the staged inputs (previous kept as `data/analyst_inputs_20261030/`); `outputs/joint_forecast/analyst_forecasts.csv`
  rerun (previous kept as `..._20261030.csv`): origins before Jun 2026 identical, Jun-Aug 2026 up to 4.1%.
- Production forecast from Sep 2026 prices: `outputs/joint_forecast/predictions/2026-11-06.csv` (11 markets, no notes;
  1-month ranges per market, D-80). Joint backtest (targets Jan 2017 to Sep 2026): MAPE 6.45 / 14.65 / 18.13 against
  "no change" 8.33 / 18.22 / 23.80; D-45 passed at all horizons over all years and at 3 and 6 months in Oct 2024 to Sep
  2026, not at 1 month there (as on 29 Oct); 80% range coverage 81.8 / 81.9 / 83.0%. Analyst truncation test passes.
- `build_gapfilled_panel.py --afex-chat` now also takes the overrides CSV extracted from the AFEX WhatsApp export
  (`data/external/20261106_AFEX_Chat_OldCropOverrides_Maize_Monthly_v1.csv`; identical panel), so the export, which holds
  members' names and phone numbers, is not shared. `src/climate_refresh.py` (new) scripts the rainfall / NDVI / diesel
  refresh and reproduces today's weekly drivers exactly.
- Recreation pack v4 (`Downloads/20261106_Augmentum_Recreation_FEWSNET-JointForecast_v4.zip`): code (files kept out of git and
  local-only notes excluded), data, sources, trained model, backtests, expected outputs, `RECREATE.md`, verification in
  10 stages (16 checks), all passing from a clean copy.

**Production forecast starts from October 2026 stand-ins (owner decision, 2026-11-06).** FEWS NET had published nothing
for October; the owner asked for the October stand-ins to be used, as in the 4 Nov checks.
- Panel v14 (`Downloads/20261106_FEWSNET_Maize_Monthly_GapFilled_Panel_v14_OctStandins_RevisedJulAug.xlsx`) = v11's
  options through Oct with the revised FEWS NET export. The collector file v11 used, and its October source CSV, are no
  longer on this machine; the 10 October rows were recovered from the 4 Nov session record (every value printed there)
  and the file rebuilt (`data/external/20261106_Kasuwa_WhiteMaize_Collector_2025-12_2026-10_v1_rebuilt.xlsx`). Against
  v11: the 14 revised Jul/Aug prices and two Oct stand-ins whose level ratio now includes the revised months (Damaturu
  376.41 -> 375.32, Dandume 390.12 -> 391.11); every other cell equal. October stand-ins for 8 markets (Biu 326.99,
  Damaturu 375.32, Dandume 391.11, Giwa 376.29, Kano 373.44, Kaura Namoda 362.10, Potiskum 413.64, Saminaka 320.43);
  none for Ibadan, Maiduguri, Mubi.
- Monthly panel through Oct installed as production (Sep version kept as `data/*_pit_sep20261106.*`); grid and every
  earlier cell identical, so no retrain and unchanged backtests. Import parity: Oct row = Sep world maize and freight
  carried (FRED has no Oct), CBN Oct mean rate 1,338.49 (`..._2026-10_AugSepFobFRED_OctStandin_v1.csv`); config and the
  serving model's metadata point to it.
- GRU from Oct for the 8 markets (`predictions/2026-11-06_origin2026-10.csv`); Sep file kept as `..._origin2026-09.csv`.
  Analyst: owner confirmed the Oct inputs (white = stand-ins, observed flag 0; street naira 1,377; world maize carried;
  NBS Oct blank); installed (Sep inputs kept as `data/analyst_inputs_sep20261106/`); earlier origins' forecasts unchanged.
- `joint_forecast.py live --gru-fallback <earlier GRU file>`: markets missing from the latest GRU file keep the earlier
  month's forecast, flagged in `note`. Published: `outputs/joint_forecast/predictions/2026-11-06.csv` (Oct for 8
  markets, Sep for Ibadan, Maiduguri, Mubi; Sep-only version kept as `..._origin2026-09.csv`). Backtest, production
  checks and truncation test byte-for-byte unchanged.
- Caution recorded: the stand-ins show an October rise (Dandume +23% on FEWS NET's Sep); joint 6-month forecasts 13-34%
  above October for 8 markets; the analyst's model has 3 weekly quotes for October. Rerun when FEWS NET publishes Oct.
- Recreation pack v5 (`Downloads/20261106_Augmentum_Recreation_FEWSNET-JointForecast_v5.zip`) supersedes v4.

**Bias-shifted ranges (owner go-ahead, 2026-11-06). Not adopted.** The range experiments left one open problem: in
2025-26 the ranges missed because they were off-centre, not too narrow (at 3 and 6 months every miss fell below).
`src/range_bias_shift.py` keeps each production range's width and moves its centre to where recent misses have been
(median miss over the last 12 or 6 months known at the origin, in place of the long-run median; point forecast
unchanged). Variants fixed before the run: shift12, shift12_half, shift6, shift12_own. Targets Jan 2019 to Sep 2026,
1,163 / 1,149 / 1,139 forecasts at 1 / 3 / 6 months; d75 evaluation as retrained on 6 Nov. Results in
`outputs/range_bias_shift_20261106/` (scores.csv, by_direction.csv, shifts.csv). Interval score against production
(negative = better; Newey-West t):
- 2019 to Sep 2026: no variant better at any horizon. shift12 +1.2 / +3.5 / +5.1%; shift12_half -0.6 / +0.1 / -0.1%;
  shift6 +3.0 / +3.2 / -8.5% (t -0.7 at 6 months).
- 2025 to Sep 2026, where the problem was: shift6 -4.5 / -29.7 / -33.2% (t -1.8 / -1.9 / -1.4), 6-month 80% coverage
  53.5% -> 66.7%.
- 2023-24, the rise: the same shifts cost +11.7 / +23.4 / +27.2% (shift6) and +11.3 / +17.6 / +29.5% (shift12, t 1.5 /
  2.7 / 2.0); 6-month coverage 86.0% -> 70.8-72.7%.
- shift6 puts the point forecast outside its own 80% range in 10.4% (3 months) and 13.1% (6 months) of forecasts.
Reading: the recent bias does not carry forward; it flips at turning points. The 6-month shift12 was +21 to +23% in
Jan-Jun 2024, near the peak, and -32 to -37% from Sep 2025, after the fall. A shift built from past misses lags the turn
the same way the model does, so it helps after a turn and hurts across the next one. Production ranges unchanged. The
bias in falling markets still needs new information, not a recalibration of past misses; import volumes are the
untried candidate (the street naira rate was tried inside the GRU on 26 Oct, three ways, and not kept).

**Dandume without an upstream market (owner request, 2026-11-09). Analysis only, nothing changed.** Dandume (Katsina)
is the root of the upstream map: Biu, Giwa, Kano, Kaura Namoda and Saminaka read its price as their upstream (tier 1)
and every other market chains back to it (tiers 2 to 4). Its upstream channel and mask are zero at every date.
`src/dandume_upstream.py`, outputs `outputs/dandume_upstream_20261109/` (standing.csv, upstream_value.csv,
upstream_value_groups.csv, leadlag.csv). No retraining.
1. Standing (production GRU as retrained 6 Nov; 15 scored markets; 1 / 3 / 6 months). All years: Dandume MAPE 9.3 /
   16.9 / 23.3% (median market 8.0 / 16.1 / 21.6), margin over naive +9.0 / +21.4 / +16.9% (median +7.1 / +22.4 /
   +23.3), last of 15 at 6 months. Oct 2024 on (19 forecasts per horizon): 6-month MAPE 33.0% (median 24.0), margin
   +7.6% (median +36.6), last again. Not because Dandume is harder: from Oct 2024 its naive error is below the median
   at 3 and 6 months (19.0 vs 22.0%, 37.3 vs 40.1%; 5th and 6th calmest of 15). All years it is somewhat more
   volatile (naive rank 11-12 of 15). Its misses are the same shape as everyone's, larger: at 6 months, 24.3% too high
   when the price fell (others 19.4%), 20.5% too low when it rose (others 18.8%).
2. What upstream is worth where it exists: the 14 Oct no-upstream check against the production run of that date
   (same panel v3 and grid; n 1,674 / 1,589 / 1,548). MAE gain from upstream, markets with upstream: all years +1.9 /
   +3.0 / +5.4% (NW t 0.6 / 1.2 / 1.7); Oct 2024 on +4.1 / +10.9 / +19.3% (t 0.0 / 0.9 / 1.8); tier 1 at 6 months
   Oct 2024 on +22.6% (t 2.3). Dandume's inputs are identical in both runs, so its own change is run-to-run noise: +6.3 /
   +5.6 / +1.3% all years (t 1.7 at 1 month). Per-market differences between two runs are therefore noisy to about
   +/-6%; only the 6-month gain stands clear of it. Reading: upstream is worth roughly 5% of MAE at 6 months over all
   years and about a fifth in 2024-26, which is what Dandume does without.
3. Is there a market that leads Dandume? Lead-lag screen on the production panel (each market's 1-month change at the
   origin, added to Dandume's own; NW t). Targets to Dec 2018: no market leads Dandume at any horizon (all |t| < 1.8).
   Dandume leads nearly every market (t 2.5 to 5.9 at 3 months; Giwa and Mubi weakest, 1.0 to 2.4). Targets 2019 on:
   Kano (t 3.2) and Kaura Namoda (2.8) show some lead at 1 month only, both of them markets that read Dandume, and this
   was seen in the test years, so it is not a pre-registered choice.
Conclusion: Dandume has no upstream because it is the price leader, and the data before 2019 offer no market that
leads it. It costs Dandume about what upstream gives others at 6 months; Dandume is the weakest market at 6 months
in both periods although it was not the hardest to forecast after Oct 2024. Information that could stand in would
have to be about Dandume itself and earlier than its monthly price (e.g. weekly or early-month local quotes, as the
analyst's model uses), not another market's monthly price.

**NADIH rainfall files extended to the latest HDX release; state and LGA code mapping (owner request, 2026-11-09).**
`src/rainfall_nadih_extend.py` (new). Sources: WFP's `nga-rainfall-subnat-5ytd.csv` on HDX (modified 3 Nov 2026: final
to 21 Sep 2026, preliminary 1-21 Oct) and OCHA COD-AB `nga_admin_boundaries.xlsx`, both fetched by script (HDX served
them with HTTP 200 and no key; on 6 Nov it had answered scripts with 202). Copies in `data/external/hdx_20261109/`.
- State codes: NADIH's ISO codes (worked out from alphabetical order) match OCHA's NG001-NG037 for all 37 states,
  confirmed by values: every state value from Jan 2022 to Apr 2026 equals HDX to 0.01 mm.
- LGA file (`rainfall_by_lga_dekadal_chirps_v1.0.csv`): 593 of 774 LGAs; HDX publishes 751 (the other 23 are too small
  for a CHIRPS pixel), so 158 published LGAs are not in NADIH's file. 13 LGAs are split by WFP into two areas under one
  P-code; NADIH used the pixel-weighted mean for 11 (its source_ref says so) and one area for NG022017 and NG035015
  (adm_id 1000474 and 1000288); the script learns each rule from the history. With those rules all 184,704 values from
  Jan 2022 to Apr 2026 equal HDX. Olamabolo (Kogi, NG023018) stops at Dec 2012 in NADIH's file although HDX has it
  through Oct 2026.
- Missing LGAs added (owner, same day; `--add-missing`, HDX full-history file `nga-rainfall-subnat-full.csv`, 158 MB):
  the 158 LGAs HDX publishes that NADIH's file lacks, from Jan 2001 (293,880 rows), and Olamabolo's gap Dec 2012 to Apr
  2026 (962 rows). The missing ones are mostly late in the alphabet within their state (e.g. Abia from Ugwunagbo on,
  Delta from Udu on, Kano Municipal, Ado Ekiti), which looks like a cut in NADIH's processing, not a gap in the source.
  Against the full file all 1,080,670 kept rows of NADIH's v1.0 equal HDX (0 mismatches, 2001 on). Output
  `20261109_NADIH-HDX_Rainfall_LGA_Dekadal_2001-01_2026-10_v2.csv`: 751 LGAs x 930 dekads x 2 measures (1,396,860
  rows), P-code order as the input; mapping v2 adds in_extended_lga_file. The 23 LGAs still absent have no CHIRPS pixel
  in WFP's data. v1 of the LGA file and mapping superseded the same day.
- Extension: both files replaced from 1 May 2026 (v1.0 and v1.2 held May as preliminary; v1.2's May and 1 Jun
  rainfall came from an earlier download and differed from HDX final by up to 68 mm) and run to 21 Oct 2026, the three
  October dekads preliminary. LGA: 1,080,670 rows kept, 3,552 replaced, 21,348 added. State: 67,488 kept, 259 replaced,
  1,332 added (68,820 rows). Outputs in Downloads (LGA file and mapping now v2, below): `..._LGA_Dekadal_..._v1.csv`,
  `20261109_NADIH-HDX_Rainfall_State_Dekadal_2001-01_2026-10_v1.xlsx`,
  `20261109_OCHA-HDX_Mapping_Nigeria_StatesLGAs_Pcodes_v1.xlsx`, `20261109_NADIH-HDX_Rainfall_Extension_v1.log.json`.
- The GRU's rainfall is unaffected: it uses final dekads only, already through 21 Sep 2026 since the 6 Nov refresh.

**October 2026 forecasts against the October stand-ins (owner request, 2026-11-09). Provisional.** FEWS NET had no
October price at 13:37 (monthly API 0 records; weekly series end 30 Sep). `src/score_oct2026.py`,
`outputs/oct2026_score_20261109/` (rows.csv, summary.csv). Forecasts with target Oct 2026 as the production joint
forecast would have issued them: Sep -> Oct (published 6 Nov), Jul -> Oct (cut-2026-06-01 checkpoint, July panel),
Apr -> Oct (GRU cut 2026-05-01); actuals = panel v14 stand-ins, 8 markets (AFEX for Dandume, Kano, Saminaka, Giwa,
Kaura Namoda; 2026 collector file for Potiskum, Biu, Damaturu). Joint MAPE / naive MAPE / bias / inside 80%:
- 1 month: 9.5% / 8.0% / -9.1% / 6 of 8 (backtest joint 6.5% all years, 6.7% Oct 2024-Aug 2026). Analyst alone 7.7%,
  GRU alone 12.7%. All 8 stand-ins rose from Sep; the joint called a rise for 1.
- 3 months: 22.3% / 13.5% / -22.3% / 5 of 8 (backtest 14.7% / 16.0%); the 3 misses are above the range.
- 6 months: 23.7% / 22.6% / -23.7% / 8 of 8 (backtest 18.2% / 24.9%); 7 of 8 rose from Apr, Kano fell.
Re-levelled by how far each market's September stand-in sat from FEWS NET's September (ratios 0.92-1.02): 7.3% / 20.0%
/ 21.5%, same picture. Every horizon under-forecasts: the models expected the usual harvest fall (FEWS NET Aug -> Oct
-16% to -37% in most years), the stand-ins show prices rising. Three stand-ins are AFEX old-crop quotes (Dandume,
Giwa, Saminaka) in a harvest month, when FEWS NET may record new crop, so the stick may sit high exactly here. No
verdict until FEWS NET publishes October; then rerun with its values.

**2-month horizon, GRU only (owner workplan, 2026-11-09). A check; production unchanged.** Owner: GRU-only first, the
analyst's model (1 / 3 / 6 months only, vendor code) to be asked for 2 months later. Horizons 1 / 3 / 6 untouched.
- Grid: `src/build_monthly_gapfilled.py --horizons 1 2 3 6` on panel v14 -> `data/monthly_grid_gapfilled_pit_h2_20261109.parquet`
  (panel identical to production; 1 / 3 / 6 rows identical; 1,708 two-month pairs). July vintage the same way on v3 cut
  at Jul (`..._v3_upto202607_h2`, panel identical to the one used for the 4 Nov reruns).
- Patterns (`src/patterns_2month.py`, `outputs/h2_20261109/patterns/`, FEWS NET observed only): median 2-month move Jul ->
  Sep -2.7% (56% of cases fall), Aug -> Oct -13.1% (72%), Apr -> Jun +13.7%. Do-nothing MAPE 8.6 / 14.2 / 18.3 / 24.6% at
  1 / 2 / 3 / 6 months, all years.
- Backtest (`configs/_checks/build3_monthly_parity_h2_20261109.yaml`, horizons [1, 2, 3, 6], `--require-horizons 2`, 44
  cuts, `outputs/h2_20261109/backtest/`; scored by `src/score_h2_gru.py` -> `h2_backtest.csv`): GRU MAPE 12.6% vs naive
  14.3%, margin +16.6% all years (1 month +8.2, 3 months +23.2), +22.1% in 2019-24, -2.7% Oct 2024-Sep 2026 (bias
  +7.7%), -6.4% Jan-Sep 2026. In line with the other horizons: helps over all years, about level with or behind naive since
  Oct 2024.
- Jul -> Sep 2026, point in time (`configs/_checks/build3_monthly_parity_h2_july2026.yaml`, `--cuts 2015-09-01
  --serving-cut 2026-06-01`, 1,329 training windows; forecast from the July panel; 80% range from 1,626 past 2-month
  misses): 9 FEWS NET markets, MAPE 5.8% / MAE 20.9 NGN/kg, naive 3.5% / 12.1, bias -5.5%, direction 4 of 9, 9 of 9 inside
  the 80% range (Giwa and Saminaka stand-ins also inside). Same markets, GRU's other forecasts of Sep: 1 month from Aug
  5.8% (naive 4.4%), 3 months from Jun 11.1% (naive 3.0%), 6 months from Mar 10.2% (naive 18.6%). The GRU expected the
  seasonal Jul -> Sep fall; September stayed near July (naive 3.5%), so do-nothing won at 1, 2 and 3 months.
- Jun -> Aug 2026, point in time (owner, same day): the same cut-2026-06-01 two-month model (training data through May is
  identical in the June- and July-vintage panels) forecast from the June panel (`outputs/h2_20261109/june2026_origin/`,
  `jun_aug_rows.csv`, `jun_aug_summary.csv`). Against FEWS NET's revised Aug, 9 markets: MAPE 4.6% / MAE 15.7 NGN/kg, naive
  4.8%, bias -0.5%, 9 of 9 inside the 80% range, direction 6 of 9. Same markets, backtest forecasts of Aug (today's data):
  1 month 5.6% (naive 4.6%), 2 months 4.6%, 3 months 8.2%, 6 months 7.0% (naive 18.3%). Largest misses Mubi +11.5% and
  Dandume -8.0% (Dandume's Aug was revised 310.5 -> 330.5 after the forecast).
- Jun -> Jul 2026, 1 month, GRU (owner, same day): the production checkpoint of cut 2026-06-01 from the June panel
  (`outputs/proxy_20261104/gru_serving_origin_202606_v3/`), pooled 80% range from 1,656 past 1-month misses; rows in
  `outputs/h2_20261109/jun_jul_h1_rows.csv`. Against FEWS NET's revised Jul, 9 markets: MAPE 3.6% / MAE 12.2 NGN/kg, naive
  4.4%, bias +1.2%, 9 of 9 inside, direction 8 of 9 (first-published Jul: 3.7%, naive 4.5%).

**Release lag: direct longer horizons vs recursive (owner request, 2026-11-09). A check, GRU only; production unchanged.**
Setting: FEWS NET's month o is not out on the forecast date, so the latest real price is o-1; targets stay o+1, o+3, o+6.
- Direct: one model per longer horizon from o-1: 2, 4, 7 months (production config + that horizon: heads [1,2,3,6],
  [1,3,4,6], [1,3,6,7]; `configs/_checks/build3_monthly_parity_h{2,4,7}_20261109.yaml`; grid
  `data/monthly_grid_gapfilled_pit_h123467_20261109.parquet`, its 1/2/3/6 rows identical to the earlier grids).
- Recursive: the production 1 / 3 / 6-month models with month o's price, and each market's upstream price, filled by our
  1-month forecast of o made from o-1 (`src/run.py --recursive-nowcast`, new; training unchanged; checked: feeding the
  true price reproduces the normal forecasts exactly, 357 of 357). 8.5% of recursive forecasts had no forecast for the
  upstream market (21% since Oct 2024), so their upstream input was masked.
- On time (reference): same models, month o's real price. Outputs `outputs/releaselag_20261109/`, scored by
  `src/score_releaselag.py` (releaselag_summary.csv): same target month, market and k for all three.
MAPE direct / recursive / on time / do-nothing from o-1, all years (n 1,628 / 1,593 / 1,540):
- target o+1: 12.5 / 12.7 / 8.2 / 14.1 (direct vs recursive t 0.2)
- target o+3: 19.3 / 18.2 / 16.0 / 20.6 (t 0.7, recursive ahead)
- target o+6: 26.3 / 24.6 / 22.0 / 26.5 (t 1.0, recursive ahead)
Oct 2024-Sep 2026: o+1 13.1 / 13.3 (naive 12.8); o+3 19.3 / 20.9 (t 1.5, direct ahead); o+6 30.6 / 30.8 (naive 45.5).
Jan-Sep 2026 (65-81 pairs, few target months, so the t-values are fragile): o+3 direct 12.1 vs 15.9 (t 5.3); o+6
recursive 26.2 vs 28.1 (t 2.7). Reading: over all years the two are equivalent (|t| <= 1); a one-month release delay
costs about 4 points of MAPE at o+1 and 2-3 points at o+3 and o+6 whichever is used. The recursive route needs no new
models (only the existing 1 / 3 / 6-month ones and the 1-month forecast), the direct route three more.

**FEWS NET release timing corrected (2026-11-11).** October 2026 is out: FEWS NET monthly white maize for 9 markets
(Biu 302.10, Damaturu 328.50, Dandume 345.50, Ibadan 457.50, Kano 427.50, Kaura Namoda 379.65, Maiduguri 370.00, Mubi
326.50, Potiskum 346.75 NGN/kg) and four weekly quotes per market, all visible since 10 Nov 08:21 UTC
(`collection_status_changed`), although `status_changed` says 2 Nov and the weekly rows were created 12 Oct to 2 Nov.
Our per-month checks on 6 and 9 Nov returned no October rows; the 21 and 30 Oct weekly pulls held no September weeks
although they were created by 4 Oct. Conclusion: rows become public when the month's collection is published; `created`
and `status_changed` are FEWS NET's entry dates. This overturns (a) `docs/PUBLICATION_LAGS.md`'s "public 1 to 5 days after
month end" and its 71% / 90% by-the-15th shares, (b) the 4 Nov weekly-feeder finding that weekly quotes are public about
4 days after each week, so mid-month provisional runs from the weekly feed are not possible, and (c) the 4 Nov
"correction" that Sep monthly had been published on 4 Oct: Sep was published on 3 Nov, so the 12 Oct forecast correctly
started from Aug. Upper bounds on first release from `collection_status_changed` (it moves on later edits, e.g. Jul and Aug
2026 carry 6 Oct, the day of their in-place revisions, though both were in our 2 Oct pull): Dec 2025 to Oct 2026 22, 51,
30, 34, 41, 37, 7, <=67, <=36, 34, 10 days after month end. Evidence `outputs/fewsnet_release_timing_20261111/`;
PUBLICATION_LAGS.md carries a correction note. Not yet done: rescoring and the forecast rerun with October's FEWS NET
values; the backtest's "known by the 15th" design is optimistic by these dates (the release-lag check of 9 Nov measures the
cost of one month's delay).

**Production forecast rerun from FEWS NET's October 2026 prices (owner go-ahead, 2026-11-11 / 12).** FEWS NET published
October on 10 Nov. Panel v15 (`Downloads/20261111_FEWSNET_Maize_Monthly_GapFilled_Panel_v15_OctFEWSNET.xlsx`, v14's
options plus `--fews-monthly-extra data/external/20261111_FEWSNET_API_Nigeria_WhiteWholesale_Monthly_2026-09_2026-10_v1.csv`)
differs from v14 only in October: 9 FEWS NET values replace the stand-ins or blanks (Biu 302.10, Damaturu 328.50,
Dandume 345.50, Ibadan 457.50, Kano 427.50, Kaura Namoda 379.65, Maiduguri 370.00, Mubi 326.50, Potiskum 346.75); Giwa
and Saminaka keep their stand-ins (376.29, 320.43). Installed as production (stand-in version kept as
`data/*_pit_octstandins20261111.*`); the grid gains 9 rows per horizon, every earlier row identical, so no retrain.
- GRU from October, 11 markets: `outputs/production_monthly_parity_serving/predictions/2026-11-11.csv`.
- Analyst: owner confirmed the October inputs on 12 Nov (white: FEWS NET observed for 9 markets, stand-ins flagged
  estimated for Giwa and Saminaka; yellow 5 and sorghum 8 markets from FEWS NET's October release; 36 weekly quotes;
  street naira 1,377; world maize carried from Sep; NBS Oct blank). FEWS NET also added 5 Kano yellow weekly quotes for
  Sep, which move his Sep-origin forecasts by 0.1-1.1%; the 6 Nov forecast stays as published. Installed (previous inputs
  kept as `data/analyst_inputs_octstandins20261111/`, forecasts as `outputs/joint_forecast/analyst_forecasts_octstandins20261111.csv`).
- Published: `outputs/joint_forecast/predictions/2026-11-11.csv`, 11 markets x 1 / 3 / 6 months, no fallback, origin gap
  0 at every market. Jan 2027 (3 months), NGN/kg: Biu 329.8, Damaturu 375.3, Dandume 373.5, Giwa 384.3, Ibadan 504.2,
  Kano 457.8, Kaura Namoda 409.8, Maiduguri 397.3, Mubi 353.1, Potiskum 395.8, Saminaka 346.7; mean 393.4 (Oct mean
  361.9). Nov 2026 mean 371.3; Apr 2027 mean 446.5.
- Joint backtest and production checks rerun: byte-for-byte unchanged (their targets end before October).
- Owner's own full FEWS NET pull (`Downloads/20261111_FEWSNET_Maize_Wholesale_Retail_UploadTemplate_v1.xlsx`) checked
  against panel v15, white wholesale monthly: 2,314 equal, 18 differ by 0.01 NGN/kg (rounding of half-kobo values, e.g.
  Kano Sep 2018 9,947.5 per 100 kg), 9 panel cells absent from the pull (Aug 2025, recovered from value_one_year_ago),
  0 revisions (`outputs/upload_check_20261111/`).
- Recreation pack v6 built around this forecast (supersedes v5).

**FEWS NET early access tested (2026-11-11).** The FDW API returns only published collections without a login. With the
owner's free FDW account (`src/fewsnet_auth_compare.py`, login kept in memory only; `outputs/fewsnet_auth_compare_20261111*`)
the results equal the public ones: Nigeria Sep and Oct identical, and for KE, ET, SO, MW, ZW, YE, HT (Sep public, Oct not)
0 October rows at every collection status. FEWS NET's help pages list usage policies (Public, Restricted, FEWS NET Only,
Early Warning Analysis Only) and per-document grants through a Help Desk request; no paid or partner tier, and nothing
on unpublished collections. Their approval chain (reviewer, regional, Home Office, then publish) has no stated timetable.
Decisive recheck on Nigeria between about 3 and 9 Dec 2026.

**Seasonal index (analysis only, 2026-11-11).** `src/seasonal_index.py` -> `outputs/seasonal_index_20261111/`: ratio to
a centred 12-month moving average, FEWS NET observed prices, 15 markets 2012-2026. Low in Dec (89.6), peak in Aug (113.6);
the index from years to Oct 2024 differs from all years by at most 0.6 points. Last two years, 9 FEWS NET markets: 2024/25
fell in every phase (lean season -4.8% against +14.5% normal); 2025/26 harvest fell twice the normal amount, then close
to the normal shape; Sep-Oct 2026 rose (+1.7% each month) where prices normally fall 18%, every market 11-33 points above
its own normal. Not point-in-time, so not a model input (D-59).

**Experiments with the new FEWS NET weekly pull and AFEX (owner: "free rein", 2026-11-13). Analysis only; nothing
adopted.** `src/weekly_afex_experiments.py` -> `outputs/weekly_afex_20261113/` (e1-e11). Inputs: the owner's full FEWS NET
pull of 11 Nov (weekly long CSV), AFEX weekly v4 (observed, to 4 Nov 2026), AFEX market-data API daily maize (MAZ, Jun
2023 to 11 Nov 2026; what the price is and its unit not yet confirmed by AFEX, internal only).
- Data: the pull's weekly white wholesale equals the old training panel on all 8,662 shared rows (the 233 old rows
  missing are the old proxies). FEWS NET's monthly value is exactly the mean of the month's weekly quotes (2,332 of
  2,332). 2025 is thin: one quote a month Apr-Sep 2025 and none in Oct-Nov 2024, Feb-Mar 2025, Aug and Oct 2025; full
  weekly coverage (4-5 a month, 9 markets) from Dec 2025.
- Last week vs monthly mean (e10): as a do-nothing forecast of next month, the month's last weekly quote beats the
  monthly mean by 20% MAE (1,849 market-months 2015-2026; 19% in 2015-19, 21% in 2020-Sep 24, 11% Dec 2025-Oct 2026);
  little at 3 and 6 months (5%, 2%). On the production joint backtest, adjusting the joint forecast by the last week's
  distance from the mean (weight fitted on earlier targets, about 0.35 / 0.50 / 0.47) gains 3.7% at 1 month, 0.7% and
  1.0% at 3 and 6 (t 1.2, 0.4, 0.7): the joint forecast already carries most of it. Not adopted. October 2026's last
  week sits far from the mean at Dandume (433 vs 345.5, +25%), Kano (+10%) and Biu (-10.5%).
- AFEX vs FEWS NET (e2): same-market pairs agree on monthly direction 79-86% (Dandume, Saminaka, Giwa), Kano/Dawanau 61%;
  AFEX is about 4-6% above FEWS NET at Dandume and Saminaka, 8% below at Dawanau; no lead either way (best weekly
  shift 0 to 1 week). AFEX is noisier (median weekly move 3.8% vs 2.6%).
- Nowcasting FEWS NET's unpublished month from AFEX (e3): FEWS NET m-1 x the median AFEX change m-1 -> m cut the MAPE from
  9.4% to 6.3% over May 2021-Sep 2024 (650 market-months), but not since Oct 2024 (7.2% vs 5.6%; AFEX down to 25-34
  markets and few reporting two months running). The API daily index does not lead FEWS NET (monthly changes correlate
  0.51 same month, 0.54 with the API one month later) and nowcasts barely better than naive (9.7% vs 10.2%).
- Seasonal benchmarks (e5, e7, e8): a point-in-time seasonal naive beats naive in 2020-24 (weekly 13 / 26 weeks +20% /
  +17%) but loses in 2015-19 and, monthly, in Oct 2024-Aug 2026; the production joint forecast beats it in every period
  and averaging the two makes the joint worse. The old weekly GRU (D-68) beats naive in 2020-24 (+17 / +37 / +35% at
  4 / 13 / 26 weeks) and loses in 2015-19 (-6 / -11 / -17%) on the same pairs.
- Old out-of-sample runs (D-70 to D-73) rescored against the FEWS NET weekly price of the target week (72-90 forecasts):
  still worse than naive at 4 and 13 weeks in every variant (-9% to -21%); at 26 weeks direction balance +16%, quarterly
  retrain +9%, others about 0.
- AFEX on its own (e4, e9): no week-to-week momentum (4-week change vs next 4 weeks, corr 0.03); partial reversal over a
  quarter (corr -0.45 at 13 weeks, 2021-24). Seasonal low in Oct (84.7) where FEWS NET's is in Dec; post-harvest fall from
  peak 34-46% in 2021, 2023-2025, 14% in 2022, and in 2026 no fall: the AFEX median rose Sep 325 -> Oct 367 -> first
  week of Nov 401, the API index Oct to 1-11 Nov +15%. Yellow wholesale's monthly change predicts white wholesale's next
  month (coefficient 0.14, t 2.7) beyond white's own; retail does not.

**Weekly exit signal inside the GRU (owner request, 2026-11-13). Significant gain at 1 month; worse at 3 and 6 months
since Oct 2024. Not adopted (owner's call).** Feature: log(last weekly FEWS NET quote / monthly mean) per market-month
(`src/build_weekly_exit.py`, 2,128 market-months with at least 3 weekly quotes; published with the monthly value, so known
at the forecast date), added through `features.nowcast_path` (value + mask); variant: mean of the last two weeks.
Configs `configs/_checks/build3_monthly_parity_weeklyexit_{last,last2}.yaml`; runs `outputs/weeklyexit_20261113/`
(production rerun today identical to the shipped d75 backtest, so retraining noise is 0 here); scored on the same
forecasts by `src/score_weekly_exit.py` (gru_scores.csv, joint_scores.csv). Variant "last", vs naive (DM p vs production):
- GRU 1 month: all years +8.2 -> +18.2% (p<.001), 2019-24 +15.0 -> +27.3% (p<.001), Oct 2024-Oct 2026 -17.7 -> -13.5% (p .03).
- GRU 3 months: all years +23.2 -> +24.1% (p .20); 2019-24 +30.2 -> +32.9% (p<.001); Oct 2024-Oct 2026 +19.5 -> +11.9% (worse, p .005).
- GRU 6 months: all years 23.9 -> 23.8%; 2019-24 +28.8 -> +30.1% (p .006); Oct 2024-Oct 2026 +35.0 -> +28.4% (worse, p .001).
- Joint 1 month: all years +24.7 -> +28.0% (MAPE 6.45 -> 6.21, p<.001); 2019-24 +28.4 -> +32.3% (p<.001); Oct 2024-Oct 2026
  +6.2 -> +7.4% (p .22, and now significant against naive, p .04).
- Joint 3 / 6 months: all years unchanged (p .28 / .67); Oct 2024-Oct 2026 worse (+28.1 -> +23.1%, p<.001; +35.7 -> +33.3%,
  p .008), with a larger upward bias (8.4 -> 10.0%, 18.8 -> 20.6%).
Reading: the end-of-month price is real information for next month; at 3 and 6 months the network turns it into extra
momentum, which cost it in the 2024-26 turns. A 1-month-only use (variant model at h=1, production at 3 and 6) keeps the
gain without the loss.

**Weekly GRU on real weekly prices, and a weekly joint forecast (owner request, 2026-11-18). Not recommended; monthly
joint stays production.** `src/build_oos_realweekly.py` builds `data/panel_weekly_oos2026_realweekly.parquet` and
`data/oos_grid_realweekly.parquet`: FEWS NET's weekly quotes (owner's pull of 11 Nov) as inputs and targets from
2024-09-25 (101 quotes FEWS NET dates at month end in 2025 moved to their panel Wednesday); targets usable for training
from the 15th of the next month; origins = each market's last quoted week of each month, Sep 2024-Sep 2026 (21 origins,
129 / 105 / 96 scorable forecasts at 4 / 13 / 26 weeks, 9 markets). Configs `configs/_checks/build3_weekly_realweekly{,
_balance}_20261118.yaml` (D-70 / D-73 configs, price_interp_limit_weeks 15 for the 22 Jan-30 Apr 2025 gap), quarterly cuts
2024-09-25 to 2026-09-23; runs `outputs/weekly_realweekly_20261118/`. Vs naive: quarterly -47.2 / -0.6 / +3.8% (4-week
p<.001), direction-balanced -42.7 / -2.2 / +10.6%. Weekly joint (`src/score_weekly_joint.py`: weekly price x geometric
mean of the weekly GRU change and the analyst's latest monthly change, 4w<->1m, 13w<->3m, 26w<->6m): 2017-24 on the D-68
backtest +1.8 / +19.2 / +23.1% against the GRU's +13.3 / +31.4 / +29.4% (worse even when his forecast is under 2 weeks
old); 2024-26 -13.6 / +9.5 / +22.1% against -47.2 / -0.6 / +3.8% (better). Neither beats the monthly joint on Oct 2024-Oct
2026 (+6.2 / +28.1 / +35.7%, monthly targets). One-pager: `Downloads/20261118_Augmentum_OnePager_FEWSNET-WeeklyJointForecast_v1.docx`.

**Driver weights of the joint forecast, rough platform view (owner request, 2026-11-23).** `src/driver_weights.py` ->
`outputs/driver_weights_20261123/`: GRU pushes from the integrated-gradients attribution (today's serving model on past
months); analyst pushes = his re-learned weights x clipped signal values, his 3- and 6-month regime switch split the same
way (0.25 feature model + 0.25 inflation/seasonal + 0.5 import window when open); joint = pushes mixed by the approved
weights (0.75 / 0.5 / 0.25 analyst). Relevance = mean absolute push as a share of all drivers' (starting drift left out),
1,527-1,598 forecasts per horizon, origins Jan 2017 to Aug 2026. Joint, 1 month: weekly in-month signals 43%, recent price
path 18%, import cost gap 8%, exchange rate 7%, time of year 7%, producing areas 7%; 3 months: time of year 25%, exchange
rate 15%, producing areas 15%, import gap 13%; 6 months: time of year 20%, import gap 16%, producing areas 15%, exchange
rate 14%, rainfall and greenness 13%, year-earlier prices 12%. Analyst half at 1 month: weekly signals 61%. Interactive
draft: claude.ai artifact "Joint Forecast Drivers" (data files from `src/driver_weights_export.py`).

### Driver view for sharing, joint forecast only (2026-11-23)

Owner request: a short blurb per driver, the joint view only (no GRU or analyst breakdown), a 12-month chart of each
driver at a sample location, as one HTML file to show others. `src/gru_attribution.py` rerun on panel v15
(`outputs/gru_attribution_20261123/`, 1,663 forecasts, now to the October 2026 origin; the 26 Oct 2026 run in
`outputs/gru_attribution/` is left as it was); `src/driver_weights.py` gained `--gru` and was rerun into
`outputs/driver_view_20261123/` (1,620 / 1,591 / 1,549 joint forecasts at 1 / 3 / 6 months, Jan 2017 to Oct 2026).
Shares moved by under 1 point from the August cut (weekly in-month signals 43.2% of the 1-month joint forecast).
`src/driver_view_data.py` builds `view_data.json` (11 markets with all 12 origins Nov 2025 to Oct 2026; Aba, Gombe,
Gujungu, Gwandu and Lagos lack some months); `src/driver_view_page.py` embeds it in `template.html`, giving
`20261123_Augmentum_Dashboard_FEWSNET-JointForecastDrivers_v1.html` (no data files; fonts from Google Fonts with
Georgia/system fallbacks offline). Weights 0.75 / 0.5 / 0.25 analyst as approved for the scorecards; the published
11 Nov forecast used 0.5 at every horizon, so pushes here do not add up to that file's changes at 1 and 6 months.
Uncertain: the 2025 weekly-signal share (18% vs 42-53% in other years) reflects the sparse 2025 weekly quotes, not a
change in the market.

### Driver view v2: weights per forecast run, with context (2026-11-23)

Owner request: each monthly run gets its own driver weights (as the analyst's model re-weights monthly), shown for the
November 2026 forecast, and each driver's text explains what the data showed and why the driver counts for more or less
than usual. `src/driver_weights.py` gained `--weights`; rerun with 0.5,0.5,0.5 (production D-78, not the scorecard
0.75/0.5/0.25) into `outputs/driver_view_20261123/prod/` so the November run adds up to the published file: summed
joint pushes plus drift match `outputs/joint_forecast/predictions/2026-11-11.csv` within 1 point on all 33 rows (largest
gap Potiskum 6 months, 0.94 points; the GRU is attributed on the mean of 7 seeds, production takes the median), and the
page puts that gap into the starting drift. `src/driver_run_view.py` builds the page from `template_v2.html`: 12 runs
(forecasts issued Dec 2025 to Nov 2026), 11 markets plus their average, 1 / 3 / 6 months. Weight in a run = |push| /
sum of |push| (markets averaged first for "all markets"); "usual" = the same over every run since Jan 2017. Texts are
generated from panel v15 prices and supplying-market prices, rainfall and NDVI, the weekly quotes in
`data/analyst_inputs`, the production parity file (naira rate, import cost) and the 2026-11-11 seasonal index; a reason
is only given when the data support it, otherwise the text gives the push against its typical size. Where the models'
push runs against the plain reading of the data (Kano: local maize 9% above import cost yet the import-gap push is
positive), the text says so rather than explaining it. Runs before November 2026 are today's models applied to those
months, not what was issued. Output `20261123_Augmentum_Dashboard_FEWSNET-JointForecastDrivers_v2.html` (1.7 MB, all
texts embedded).

### Driver view v3: white page, plain English, model split per driver (2026-11-23)

Owner request: white design and simpler words. `src/driver_run_view_v3.py` (reuses v2's data loading) with
`template_v3.html`: light theme only (dark-mode tokens removed, `color-scheme: light`), drivers renamed (Season, Recent
price trend, Weekly prices, Price a year ago, Naira exchange rate, Cost of imported maize, Prices in farming areas, Rain
and crop health, Other), a four-point key at the top and a six-step worked example of the arithmetic at the foot. Each
card now shows where the effect comes from: GRU part 0.5 x |GRU effect| against analyst part 0.5 x |analyst effect|
(Kano, November, 1 month: weekly prices 100% analyst; season 96% GRU; cost of imported maize 41% GRU; all drivers 38%
GRU), and flags drivers that only one model uses or where the two disagree. "Cost of imported maize" now describes the
analyst's actual signal, the national average white price (his NATW, about 359 NGN/kg in Oct 2026) against import cost at
the street rate (his IPP0, about 402 NGN/kg), 10.6% below, duty-free (GAP_FREE); v2 compared each market's own price with
the official-rate parity, which neither half uses for this driver. The worked example's Kano figures are fixed text for
the November run. Same numbers as v2 otherwise.

### One-pager on maize price drivers, fundamentals only (2026-11-26)

Owner request after feedback from management: one page, average view only, no figures. Six market fundamentals
(production, supply, cost of farming, demand, farmers holding stock, uncertainty), each with a direction label and a
source, plus the three model drivers with the largest share averaged over 1, 3 and 6 months for the November 2026 run
(all 11 markets): cost of imported maize (up; 18 / 22 / 28% share), naira exchange rate (down; 8 / 23 / 14%), prices
in farming areas (up; 4 / 27 / 9%), with the same direction at every horizon. The joint forecast rises at every
horizon in every market (published 2026-11-11: +0.2 to +4.8% at 1 month, +16 to +32% at 6). Fact check (web, 26 Nov
2026): AFEX 2026 Wet Season report projects maize down about 14% (about 1.5 Mt) and USDA FAS about 5% (10.9 Mt), but
NAERLS projects 11.67 Mt with yields up, so the page says surveys disagree; "record low" was not confirmed and is not
used. Fewer farmers planting because of fertiliser costs: reported (AFEX, Daily Trust and Voice of Nigeria for 2025),
with no national planted-area data. Demand: USDA FAS expects feed-miller demand flat, so "steady", not "growing".
Holding stock: traders cited by Nairametrics (1 Nov 2026) held back supply in October; late-November reports show new
harvest easing some markets. Government plans to release fertiliser and stored grain (Nov 2026). The granular driver
pages (v1 to v3) stay in-house.

**D-81: pack v7, two model changes adopted (2026-11-17).** Adoption rule: better over all years and in 2019-24 on the
pack's scorer (`joint_forecast.py evaluate`, shared forecasts Jan 2017 to Sep 2026 targets).
1. Inflation Adjusted, 1 and 3 months: seasonal index measured against a centred 13-month moving average instead of the
   calendar-year mean (`SI_MODE='ma13'` in `vendor/analyst_v4/v2_models.py`). The calendar-year mean leaves the trend
   within a year in the index, which in shock years (2016, 2020, 2023-24) passes the year's rise or fall into the
   "seasonal" pattern. Each vintage uses months to June of its year only (the centred average needs 6 months after);
   months not yet covered fall back to his method. Not used at 6 months (worse there).
2. Inflation Adjusted, 6 months: previous-harvest-fall signal `n_lspf` (national white log price at its low after last
   year's harvest, Oct to Jan, minus last year's lean-season high, Jun to Sep), for forecasts made Feb to Jul; 0 otherwise.
   Tested at 3 months: no gain.
3. GRU, 3 and 6 months: geometric mean of three GRUs differing only in lookback (6, 9, 12 months;
   `configs/..._parity_lb9.yaml`, `_lb12.yaml`, `src/gru_lookback_ensemble.py`). 1 month stays lookback 6 (every other
   lookback is worse there). Lookbacks 3 and 12 alone, and 3+6+9+12, also tested; 6+9+12 was the best balance.
Joint forecast formula unchanged. His model with neither change: `src/analyst_forecast.py --model v6`.

| Joint forecast, error / direction right | 1 month | 3 months | 6 months |
|---|---|---|---|
| Pack v6 | 6.45% / 71.8% | 14.65% / 73.9% | 18.13% / 72.3% |
| Seasonal index + harvest fall only | 6.44% / 71.8% | 14.43% / 74.9% | 17.85% / 73.5% |
| GRU ensemble only | 6.45% / 71.8% | 14.52% / 75.3% | 17.85% / 72.2% |
| **Pack v7 (both)** | **6.44% / 71.8%** | **14.27% / 76.1%** | **17.60% / 73.6%** |

By period, pack v7: 2019-24 error 6.56 / 13.95 / 16.37%; Oct 2024 to Aug 2026 6.69 / 15.69 / 23.78%. The GRU ensemble
is slightly worse than the single GRU since Oct 2024 (3 months 15.42 -> 15.69%, 6 months 23.48 -> 23.78%): watch it.
80% range coverage, all years: 82.1 / 82.3 / 83.1% (v6 81.8 / 81.9 / 83.0); 6 months Oct 2024 on still 56.6%.
D-45 unchanged (passes all years at every horizon; 1 month Oct 2024 on still not significant).
Look-ahead truncation test of both analyst runs at 8 origins: max relative difference 4e-16.
Cost: two extra GRU training runs per quarterly retrain (backtests at 3 and 6 months plus a serving model each);
two extra `predict.py` calls a month.
Live forecast from October 2026 against pack v6's (11 Nov): 1 month mean 370.9 vs 371.3; 3 months 393.7 vs 393.4
(-1.5% to +2.5% by market); 6 months 459.1 vs 446.5 (+1.4% to +4.0%, mostly the harvest-fall signal).
Tested and not adopted (analysis, 13-17 Nov): real-price reversion gap, median / trimmed / shock-excluded seasonal
index, rolling and distribution features, market 36-month gap, rise-so-far signal, regression settings, stretching
forecasts (always or volatility-gated), training on FEWS NET-observed outcomes only, south premium, farmgate signals,
outlier cleaning, retail prices, short-window price-level gaps, national production (AFEX/USDA), naira change and
import-parity gap as forecast corrections.

**D-82: pack v8, three signals added to the analyst model (2026-11-18).** Same adoption rule as D-81. All three enter
the national part of his feature model, in both of its runs (src/analyst_forecast.py MODELS["v8"]).
1. Fertiliser cost at planting `n_fert`, forecasts made Jan-Jun, every horizon: ln(national retail price of a 50 kg bag,
   year y-1 average of NPK 15-15-15 and urea; AfricaFertilizer via NADIH, annual) minus ln(national white maize, Apr-Jun
   of y-1), minus its mean over earlier years (>= 3). Expensive fertiliser relative to maize at planting -> less applied ->
   smaller harvest -> stronger lean season. 2010-25: correlation 0.87 with the next lean-season rise; effect holds with the
   maize price held fixed (fertiliser t = 3.7). Urea alone and NPK alone each give most of the gain; Jan-Jun is the
   window that lands in the lean season (Jan-Sep or Feb-Aug lose the gain).
2. Farmer holding `n_hold`, forecasts made Oct-Jan, every horizon: last lean-season rise (national white ln price,
   Jul-Sep high minus May) vs the same calendar month of earlier years. A big run-up -> farmers hold the new harvest ->
   shallower post-harvest fall. Alone: -0.04 / -0.10 / -0.07 points (below the bar); adds to fertiliser.
3. Land-border closure flag `n_border`, 6 months only: 1 while Nigeria's land borders (Aug 2019 - Dec 2020) or the Niger
   border (Aug 2023 - Mar 2024) are closed (data/external/20261118_LandBorderClosures_v1.csv, maintained by hand).
   Joint 6-month forecasts in those months were 18-20% too low. One flag for both episodes lets 2023-24 learn from
   2019-20; separate flags gave nothing. No effect at 1 and 3 months.

| Joint forecast, error / direction right | 1 month | 3 months | 6 months |
|---|---|---|---|
| Pack v7 | 6.44% / 71.8% | 14.27% / 76.1% | 17.60% / 73.6% |
| + fertiliser | 6.43% / 72.1% | 13.83% / 77.7% | 17.31% / 74.0% |
| + fertiliser + holding | 6.40% / 72.5% | 13.70% / 77.6% | 17.26% / 74.0% |
| **Pack v8 (all three)** | **6.40% / 72.5%** | **13.70% / 77.6%** | **17.13% / 73.9%** |

Pack v8 by period (error): 2019-24 6.44 / 13.26 / 15.92%; Oct 2024 to Aug 2026 6.67 / 15.10 / 23.05%. D-45 unchanged.
80% range coverage all years 82.8 / 82.9 / 83.3%. Truncation test of both runs at 8 origins: max relative difference 4e-16.
Live (from Oct 2026 prices) vs pack v7: -0.9% / -2.1% / -1.9% at every market (farmer holding is active in October).
Limits: (a) fertiliser is annual; the year-y average is assumed usable from January y+1; monthly AfricaFertilizer prices
requested (planting-season Apr-Jun prices would be known by July). (b) The 2026 price is not in the file: Jan-Jun 2027
forecasts need it (analyst_forecast.py warns). (c) Only 8 seasons (2019-26) carry the fertiliser signal in the backtest.
(d) The border flag has learned from two episodes and must be switched on by hand at an announcement; when it is, also
review the 6-month upper range by hand.
Tested and not adopted (17-18 Nov): month number, Ramadan / Eid / Christmas; season early/late, new-crop arrival, crop
greenness, dry-season harvest; LGA rainfall (onset, cumulative, Jul-Aug) by market and for the belt; maize vs sorghum,
harvest-price incentive; other crops (cowpea, millet, groundnut, rice, gari, soybean, sesame); Niger export ban, CBN FX
restriction, export pull; ACLED conflict (belt, north-east, abductions); calendar-local training; phase momentum;
same-month bias correction; squared terms; LSTM, LightGBM, SARIMA, Holt-Winters, Prophet alone and blended at 25-50%.

**D-83: pack v8.1, final blend weights and delivery rules (owner decisions, 2026-11-30).** For the software team's
recreation pack. Data, trained models and the analyst's model are pack v8's (D-82), unchanged.
1. Analyst weight 0.75 / 0.50 / 0.25 at 1 / 3 / 6 months (the 18 Nov approved weights), replacing the 0.75 / 0.60 / 0.60
   tried from 20 Nov after the weight grid. On the v8 backtest (all shared pairs, all years) MAPE 6.31 / 13.70 / 17.81%,
   direction right 73.1 / 77.6 / 73.9%, MAE 27.5 / 31.9 / 33.0% below the do-nothing forecast; 80% range coverage
   83.9 / 82.9 / 83.7%. Against 0.75 / 0.60 / 0.60: 3 months 13.70 vs 13.64% MAPE (p = 0.51) with direction 77.6 vs
   77.0%; 6 months 17.81 vs 17.06% (p < 0.001 in the 20 Nov grid, the 0.6 weight better), and at 0.25 the joint
   6-month MAPE is slightly above the analyst model alone (17.72%). The owner chose 0.25 at 6 months knowing this.
2. Accuracy is quoted at a 0.5% cushion on official FEWS NET prices only: an actual move under 0.5% counts as direction
   right; an error within 0.5% of the actual price counts as 0 and larger errors count in full ("only zero errors inside
   the band", 27 Nov; the 20 Nov script also took the band off larger errors). All years: MAE 15.63 / 34.17 / 47.69
   NGN/kg, MAPE 6.27 / 13.62 / 17.70%, direction 79.6 / 79.5 / 76.2% (n 1,453 / 1,380 / 1,291). Replaces the 20 Nov 0.1%
   standard.
3. A market without an analyst forecast is published as the GRU alone, flagged `gru_only`, with ranges from the GRU's
   own past misses (the guide said this since D-78; the code had left the row blank, "joint not issued").
4. Two files per run: the internal file (all model columns) and a delivered client file (market, state, forecast date,
   price and target month, horizon, forecast and 80% / 90% ranges in NGN/kg, latest price and whether it is FEWS NET or
   a stand-in, the two fallback flags, note). `src/joint_forecast.py live --client-out`.
5. One official run a month, after FEWS NET publishes the month (judged by the data the API returns), dated the 15th of
   the month after the latest price month; no provisional early-month runs (the question left open on 4 Nov). FEWS NET's
   weekly quotes are released with the monthly values, so they give no earlier run.
6. Giwa and Saminaka stay in the delivered output from stand-ins; the AFEX-derived files ship to the software team as
   NADIH-side and are not passed outside NADIH until AFEX agrees.
Reference forecast: from October 2026 (FEWS NET had not published November by 30 Nov), `recreation/expected/
joint_predictions_2026-11-30_{internal,client}.csv`.

**D-84: official FX rate for 2026 not adopted (E-015, 2026-12-08; waiting for Izzy's approval).** For Jan to Oct 2026 the
analyst model read the official CBN rate in place of the street rate (`src/fx2026_official_rate_check.py`). Joint
forecasts moved by a median 0.27% (max 0.77%). 2026 forecasts at the 0.5% standard, street vs official: 1 month
direction 72.2 vs 73.6%, error 4.55 vs 4.57%; 3 months 88.9 vs 88.9%, 7.94 vs 8.21%; 6 months 100 vs 100%, 8.66 vs
8.88%. All years: no material change (3 months 13.62 vs 13.63%). The street rate stays.
