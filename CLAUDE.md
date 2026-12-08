# CLAUDE.md

Context for Claude Code working in this repo.

## What this is

An evaluation of two neural architectures (RNN, GRU) for a production forecasting
problem, not a research playground. The protocol is governed by `PROJECT_HANDOFF.md`
sections 5.2 (evaluation) and 5.3 (change control), which the owner has marked as
locked decisions.

Domain: weekly wholesale white maize prices, 15 scored markets in Nigeria, NGN per
kilogram, 2015-2024. Partners are the Gates Foundation and NADIH.

**As of D-36 (2026-09-16), the only benchmark for these models is the naive
(do-nothing) forecast.** The panel fixed-effects model (`panel_fe`) is a separate
workstream managed internally by the owner; do not compare these models against it,
do not report `vs_panel_fe_pct` as a headline figure, and do not treat
`change_control`'s 5%-vs-incumbent gate as the pass/fail criterion for this
workstream going forward. This replaces the "challenger vs incumbent" framing this
file used before D-36 -- see `docs/DECISIONS.md` D-36 for the owner's instruction and
full rationale. The underlying data and code that recompute `panel_fe` on the same
pairs are left in place (nothing was deleted, D-16's own precedent), since dropping
them would also be a real, code-level change and that is not what was asked for --
they are simply no longer what this workstream reports against or is judged by.

## Production models (owner decisions 2026-09-28, 2026-10-05 and 2026-10-29)

One production forecast per workstream; everything else is decommissioned (`docs/DECOMMISSIONED_20260928.md`).
- FEWSNET (main, D-78, 2026-10-29): the JOINT FORECAST. Our origin price x the weighted geometric mean of two predicted
  changes (analyst weight 0.75 / 0.50 / 0.25 at 1 / 3 / 6 months, D-83, 2026-11-30; client and internal files per run): (1) the D-77 GRU below, unchanged, and (2) the analyst's Inflation Adjusted model, his code unchanged in
  `vendor/analyst_v4/`, run as published (headline inflation lagged one month) by `src/analyst_forecast.py --inputs
  data/analyst_inputs` (feature model at 1 month, import switch at 3 and 6). Since D-79 (2026-10-30) his inputs are
  plain CSVs (`src/analyst_inputs.py`), updated monthly from the sources by `src/analyst_inputs_update.py`; no
  workbook in the loop (`--workbook` remains for comparing with what he sends).
  Latest forecast (11 Nov 2026, `outputs/joint_forecast/predictions/2026-11-11.csv`): from October 2026 FEWS NET
  prices for 9 markets (published 10 Nov) and stand-ins for Giwa and Saminaka (panel v15); rerun when FEWS NET publishes
  November.
  `src/joint_forecast.py live` combines them and adds 80% / 90% ranges (each market's own past misses at 1 month, D-80,
  2026-11-06; pooled over markets at 3 and 6); GRU alone where he has no forecast. Monthly
  routine in `RUNBOOK.md` ("Monthly joint forecast"); checks in `outputs/joint_forecast/production_checks/`
  (`src/joint_production_checks.py`, `src/analyst_truncation_test.py`). Do not edit `vendor/analyst_v4/`; changes
  to his model come from him.
- FEWSNET GRU component (D-77, 2026-10-12, replacing D-68's weekly config; production on its own until D-78): monthly GRU on
  `configs/build3_monthly_fxdaily_gapfilled_pit_parity.yaml`: gap-filled FEWS NET panel v3
  (`src/build_gapfilled_panel.py` -> `src/build_monthly_gapfilled.py --published`), forecast on the 15th
  of the month after the latest price month, daily CBN FX scores, drivers one month back, upstream market price for the same month (no lag), import-parity
  gap (`attach_parity`), no blend. Evaluation `outputs/d75_monthly_parity_pit/h{1,3,6}`; serving model
  `outputs/production_monthly_parity_serving/` via `src/predict.py`. The weekly D-68 config
  (`configs/build3_fxdaily_fxonly_pit.yaml`) is now the reference; `docs/PUBLICATION_LAGS.md` and
  `docs/DATA_FRAGILITY.md` record the data timing and risks.
  Every other config, and every `experiment/` branch, is an ongoing experiment, not
  production: `docs/MODEL_STATUS.md` lists them.
- AFEX (afex-multicommodity, D-76): GRU on
  `configs/afex_operational_full_exog.yaml`, blend from `src/afex_benchmarks.py`.
Retired configs are in `configs/_archive/`; retired outputs in
`outputs/_archive/20260928_decommissioned/`. Do not re-run them without
being asked. Any seasonal index or scaling statistic feeding a forecast
must be point-in-time (D-59/D-76 found the original blends were not), and every
input must be what was published by the forecast date (D-67 found the weekly
panel's diesel, rainfall and NDVI were not).

## Hard rules

**Do not regenerate the evaluation grid.** Read `(market, origin, horizon)` from
`07_panel_fe_forecasts.parquet`. The grid looks weekly but is per-market 4-weekly
and staggered across markets. Regenerating it as one global sequence keeps 558 of
1,601 pairs and produces a result that moves with the grid rather than the model.
This is the single largest error in the prior session; `docs/DECISIONS.md` D-01 has
the detail.

**Do not change locked protocol values without being asked.** Horizons are 4, 13, 26
weeks. Gate horizons are 4 and 13. Threshold is 5% MAE. Walk-forward is expanding,
not rolling. These come from §5.2 and §5.3 of the handoff.

**Always score the naive benchmark on the same pairs as the challenger.** Never
compare an MAE from one grid to an MAE from another. `metrics.paired_table` does
this correctly; do not bypass it. (Before D-36 this rule was phrased around the
incumbent specifically; the principle -- never let the challenger and its benchmark
be computed on different pairs -- is unchanged, only which benchmark it applies to.)

**Never let a test window, or a statistic derived from one, reach a fit.** Scalers fit
on training rows only. A fit at cut `c` uses only windows whose last target lands at
or before `c - 1` weeks.

**Superseded by D-36, kept for history:** this rule used to read "Read
`change_control.json` from the conditional runs -- the incumbent appears to have
been measured with drivers known in advance, so only the conditional arm is
comparable to it." That comparability question no longer matters for this
workstream's headline reporting, since the incumbent is out of scope entirely. The
conditional/unconditional distinction itself still matters for the next rule
(foreknowledge is foreknowledge regardless of what it's being compared against), so
`docs/CONDITIONAL_CONVENTION.md` is still worth reading for that reason.

**Log rather than smooth.** Every fill, drop, skip and fallback goes into
`cleaning_log.json` or `split_log.csv` with a count and a reason. The owner checks
outputs for errors themselves and needs edge cases surfaced, not tidied.

**Never present a conditional figure as achievable accuracy.** It assumes perfect
foresight of rainfall, diesel and upstream prices.

## Units and conventions

- Prices are **NGN per kilogram**. Do not convert to metric tonnes; the owner does
  all unit conversions.
- MAE is in NGN/kg and is the primary metric.
- `vs_naive_pct`: **positive means the challenger is better.** This is the only
  benchmark comparison reported as of D-36; `vs_panel_fe_pct` still exists in
  `paired_table`'s output (nothing was removed from the code) but is out of scope
  for this workstream's headline reporting -- see "What this is" above.
- Deliverable filenames follow `YYYYMMDD_Source_Type_Description_vN.ext`.

## Layout

    RUNBOOK.md             step-by-step execution instructions
    configs/build3_fxdaily_fxonly_pit.yaml  the production config (GRU, D-68)
    configs/build3.yaml    the previous flagship (D-59), the no-FX reference
    configs/_archive/      retired configs, incl. build1 (replication) and build2
    src/data.py            panel loading, grid consumption, window construction, scaling
    src/model.py           RecurrentForecaster (RNN|GRU), train_one, predict
    src/walkforward.py     retrain cuts, purged splits, recency weights
    src/metrics.py         MAE/MAPE/direction, paired tables, Diebold-Mariano, the
                           gate (defined against the incumbent; not this workstream's
                           pass/fail criterion as of D-36, see "What this is" above)
    src/run.py             the runner
    src/report.py          reads finished runs, retrains nothing
    src/summary_table.py   consolidated MAPE/MAE table across all runs
    src/audit.py           reproduces docs/DATA_AUDIT.md
    src/diagnose_convention.py  reproduces docs/CONDITIONAL_CONVENTION.md

The two builds share one source tree. `--kind RNN|GRU` selects the recurrent cell and
nothing else, so an RNN-versus-GRU difference is attributable to gating alone.

## Commands

    python src/audit.py
    python src/diagnose_convention.py
    python src/fetch_cbn_fx.py --out data/external/<YYYYMMDD>_CBN_API_Nigeria_USDNGN_Daily_<first>_<last>_v1.csv
    python src/run.py --config configs/build3_fxdaily_fxonly_pit.yaml --kind GRU --convention unconditional --smoke
    python src/run.py --config configs/build3_fxdaily_fxonly_pit.yaml --kind GRU --convention unconditional \
        --baseline data/baseline_h4h13_extended.parquet --require-horizons 4 13 \
        --out outputs/production_fxdaily_pit_extended/GRU_unconditional
    python src/regime_blend.py --run-dir outputs/production_fxdaily_pit_extended/GRU_unconditional --out outputs/regime_blend_soft_production/GRU
    python src/report.py
    python src/report.py --gate
    python src/summary_table.py --csv outputs/20260818_MAPE_summary.csv

`--smoke` runs 3 cuts, 1 seed, 4 epochs. It proves the pipeline, not the model, and
tags `smoke: true` in metadata so nothing downstream mistakes it for a result.

## Data paths

Both configs default to `data/`. `run.py` takes `--panel` and `--baseline` overrides.
Files needed:

- `panel_weekly.parquet` (10,352 rows, 27 columns; the white-maize panel)
- `07_panel_fe_forecasts.parquet` (4,803 rows; carries both `panel_fe` and `naive`)
- `baseline_h4h13_extended.parquet` (the D-56 grid the production run uses)
- `external/20261002_CBN_API_Nigeria_USDNGN_Daily_2001-12_2026-09_v1.csv` (the CBN
  daily rate the production config reads; `data/` is not in git, so rebuild it with
  `src/fetch_cbn_fx.py`, which reproduces this file byte for byte)

`panel_weekly_yellow.parquet` is a variety split the incumbent did not use.
`climate_weekly_by_market.parquet` is already merged into the panel.

## Things that will bite

1. **`pivot_table` silently drops all-null rows**, which shortens the date index and
   makes `get_loc` fail on 15 full-panel outage weeks. `load_panel` reindexes onto an
   explicit weekly index. Keep it that way.
2. **Two market names contain commas**: `Gwandu, Dodoru`, `Ibadan, Bodija`,
   `Kano, Dawanau`, `Lagos, Mile 12`. Anything that flattens market names into a
   comma-joined string will corrupt them.
3. **Dandume has no upstream market.** Its `upstream_price` is null at every date by
   construction. Channel 10 is the availability mask; a zeroed upstream channel
   without the mask reads as "upstream did not move," which is a different claim.
4. **`config.yaml` versus outputs.** Owner decision D-25 of 2026-08-12 made panel FE
   production, replacing the earlier C8 ensemble, but older documents still call C8
   production. Panel FE was this project's incumbent; as of D-36 (2026-09-16) this
   workstream no longer compares against any incumbent, panel FE included, so this
   is historical context rather than a live comparison target. Do not reintroduce
   C8 comparisons, and do not reintroduce panel FE comparisons either without being
   asked.
5. **The context file's "26,300 parameters" is wrong.** It cannot be identical for an
   RNN and a GRU at equal hidden size. Report measured counts; do not target it.
6. **The purge falls back** when it would leave too little training data:
   26 -> 13 -> 0 weeks in the current build3.yaml (`purge_weeks: 26`; this was
   78 -> 39 -> 0 in an older config, update this line again if it changes). The
   applied value per cut is in `split_log.csv`. If it is falling back at most
   cuts, say so rather than reporting the requested value.

## When something looks too good

The prior session's worst error produced a headline that moved from "+14%" to "−25%"
without the model changing. The rule that came out of it: **if a result swings and
the model barely moved, suspect the measuring stick, not the model.** Check n first,
then whether the naive benchmark was recomputed on the same pairs, then seed spread.

## Writing style for any documents produced here

Plain and direct. No em-dashes; use semicolons or rewrite. Avoid "comprehensive",
"successfully", "strategically", "demonstrated". Explain why a choice exists, not
only what it does. Cite specific files, columns and row counts rather than describing
things in the abstract. Flag what is uncertain instead of smoothing it over.
