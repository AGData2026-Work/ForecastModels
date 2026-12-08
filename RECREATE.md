# Recreating the FEWSNET maize price forecast (D-78 joint forecast), pack v8.1

**Pack v8.1 (30 Nov 2026): the owner's final weights and delivery rules (D-83 in `docs/DECISIONS.md`). Data, trained
models, analyst inputs and the analyst's model are pack v8's, unchanged.** Supersedes the pack v8 zip of 18-19 Nov
(`20261118_FEWSNET_Maize_Forecast_Pack_v8.zip`), whose reference forecast was the 50/50 blend.

## What the platform must do (D-83)

1. **Blend weights.** Joint forecast = our latest price x (GRU change)^(1 - w) x (analyst change)^w, with the analyst
   weight w = **0.75 at 1 month, 0.50 at 3 months, 0.25 at 6 months**; changes are each model's forecast over its own
   starting price. Set in `src/joint_forecast.py` (`ANALYST_WEIGHT`); `--weights` exists only for re-scoring.
2. **When to run.** One official run a month, after FEWS NET publishes the latest month. Decide "published" by pulling
   the data (one request per month, Nigeria, with a cache-busting parameter) and finding the month's rows, not from a
   status date; FEWS NET's weekly quotes come out with the monthly values, not before. Recent releases: September 2026
   on 3 Nov, October on 10 Nov; November is expected about 3-10 Dec. The forecast is dated the 15th of the month after
   the latest price month (October prices -> 15 Nov). No provisional or early-month runs.
3. **Markets.** The 11 markets with a recent price: 9 from FEWS NET (Biu, Damaturu, Dandume, Ibadan, Kano, Kaura Namoda,
   Maiduguri, Mubi, Potiskum) and Giwa and Saminaka from stand-ins (FEWS NET stopped reporting them after Jan 2025).
   The client file says which (`latest_price_source`).
4. **No analyst forecast for a market:** publish the GRU alone, `gru_only = True`, with ranges from the GRU's own past
   misses (same range rule). **No latest-month price for a market:** keep its forecast from the earlier month
   (`live --gru-fallback <earlier GRU file>`), `from_earlier_month = True`.
5. **Two files per run.** `src/joint_forecast.py live ... --out <internal file> --client-out <client file>`:
   - internal file: every model column (section 5 below), kept for audit and scoring;
   - client file: what is delivered, one row per market and horizon:

| Column | Meaning |
|---|---|
| market, state | FEWS NET market name (four names contain a comma: quote CSV fields) and its state |
| forecast_date | the 15th of the month after the latest price month (YYYY-MM-DD) |
| price_month, target_month | latest price month and the month forecast (YYYY-MM) |
| horizon_months | 1, 3 or 6 |
| forecast_ngn_per_kg | **the forecast**, wholesale white maize, NGN per kg (never converted to tonnes) |
| lo80_ngn_per_kg, hi80_ngn_per_kg, lo90_ngn_per_kg, hi90_ngn_per_kg | 80% and 90% ranges |
| latest_price_ngn_per_kg | the price the forecast starts from |
| latest_price_source | "FEWS NET" or "stand-in (<panel flag>)" |
| gru_only, from_earlier_month | the two fallback flags (True / False) |
| note | blank, or why the row needs attention |

6. **Accuracy standard to quote (owner, 27-30 Nov):** official FEWS NET prices only (origin and target both observed);
   an actual move under 0.5% either way counts as direction right; an error within 0.5% of the actual price counts as
   0, larger errors count in full. `python src/direction_cushion.py --out outputs/direction_cushion` (0.5 is the
   default), file `outputs/direction_cushion/summary_cushion0.5.csv`, rows `system == "v8"`.

| Joint forecast, weights 0.75 / 0.50 / 0.25 | 1 month | 3 months | 6 months |
|---|---|---|---|
| All years (Feb 2017 to Sep 2026 targets): MAE, NGN/kg | 15.63 | 34.17 | 47.69 |
| All years: MAPE | 6.27% | 13.62% | 17.70% |
| All years: direction right | 79.6% | 79.5% | 76.2% |
| Forecasts scored | 1,453 | 1,380 | 1,291 |
| Oct 2024 to Sep 2026: MAE / MAPE / direction | 23.16 / 6.17% / 74.5% | 53.37 / 14.48% / 80.0% | 88.98 / 23.95% / 85.4% |
| Sep-Oct 2026, 1 month as published / real-time replay | 15.86 / 4.39% / 15 of 18 | | |

On every shared pair (no cushion; `outputs/joint_forecast/backtest/summary.csv`) the joint forecast's MAE is 27.5%,
31.9% and 33.0% below the do-nothing forecast's at 1, 3 and 6 months; 80% ranges held the outcome 83.9%, 82.9% and
83.7% of the time. Do not quote the cushioned figures without the rule in the paragraph above.

7. **Data handling.** Giwa's and Saminaka's stand-ins use AFEX data (`sources/*AFEX*`), which is internal to the NADIH
   team until AFEX agrees to wider sharing; the software team receives it as NADIH-side (owner, 30 Nov). Do not pass
   those files, or forecasts labelled as built from them, outside NADIH. The AfricaFertilizer file is CC BY-NC 4.0.

## Reference forecast and checks

`recreation/expected/joint_predictions_2026-11-30_internal.csv` and `..._client.csv`: from October 2026 prices (FEWS NET
for 9 markets, stand-ins for Giwa and Saminaka), dated 15 Nov 2026; every market has an analyst forecast, so no row is
GRU only. 1-month values equal pack v8's 0.75-weight runs; 3 and 6 months move with the weights. `python
recreation/verify_recreation.py` checks every stage; stage 6 now checks both files and stage 7 the backtest and
production checks at these weights (the `--weights 0.5 0.5 0.5` overrides are gone).

Changed in v8.1: `src/joint_forecast.py` (weights; GRU-only fallback with GRU ranges; `client_file()` and
`--client-out`, `--panel`), `src/direction_cushion.py` (0.5% default; zero only inside the band),
`tests/test_joint_forecast.py` (weights; two new tests), `recreation/verify_recreation.py`, `recreation/expected/`
(new reference forecast; backtest and production checks; the 18 Nov 50/50 reference removed), `outputs/joint_forecast/`
(backtest, production_checks, predictions/2026-11-30_*), `outputs/direction_cushion/summary_cushion0.5.csv`, `RUNBOOK.md`,
`CLAUDE.md`, `docs/DECISIONS.md` (D-83). `summary_cushion0.1.csv` and `summary_cushion1.csv` are kept from 20 Nov and use
the earlier MAE rule (larger errors also lost the band). `outputs/joint_forecast/predictions/2026-11-19_ownerweights.csv`,
`2026-11-20_weights_075_06_06.csv` and their `production_checks_*` folders are history, not production.

Pack v8 notes follow; where they differ from the above, the above holds.

# (Pack v8 notes)


**Pack v8 (18 Nov 2026): three signals added to the analyst model, same data and GRU as pack v7 (D-82 in
`docs/DECISIONS.md`).**
- Fertiliser cost at planting (forecasts made January to June): last year's national fertiliser bag price (NPK 15-15-15
  and urea, AfricaFertilizer via NADIH) against the national maize price in April-June, vs earlier years.
- Farmer holding (forecasts made October to January): how much prices rose in the lean season just past, vs normal.
- Land-border closure flag (6 months only): on while land borders are closed to goods.

| Joint forecast, average error / direction right | 1 month | 3 months | 6 months |
|---|---|---|---|
| Pack v6 | 6.45% / 71.8% | 14.65% / 73.9% | 18.13% / 72.3% |
| Pack v7 | 6.44% / 71.8% | 14.27% / 76.1% | 17.60% / 73.6% |
| **Pack v8** | **6.40% / 72.5%** | **13.70% / 77.6%** | **17.13% / 73.9%** |

New files: `data/external/20261118_NADIH_AfricaFertilizer_RetailPrices_Annual_2010-2025_v1.3.csv` (CC BY-NC 4.0) and
`data/external/20261118_LandBorderClosures_v1.csv`. Changed: `vendor/analyst_v4/v2_models.py` (three options, off by
default), `src/analyst_forecast.py` (`--model v8` is the default; `v7` and `v6` reproduce the earlier packs),
`src/analyst_inputs.py`, `src/analyst_truncation_test.py`, `recreation/` (expected files, verify script). The live
joint forecast is `recreation/expected/joint_predictions_2026-11-18.csv` (supersedes v7's of 17 Nov).

**Monthly routine additions.** (1) Each January, add the previous year's national AfricaFertilizer prices (NPK
15-15-15 and urea) to the fertiliser file before the January forecast; `analyst_forecast.py` warns if it is missing.
**The 2026 price is needed before the January 2027 forecast.** (2) When a land-border closure (or reopening) is
announced, add or close a row in `20261118_LandBorderClosures_v1.csv`, and review the 6-month upper range by hand.

Pack v7 and v6 notes follow; where they differ from the above, the above holds.

# (Pack v7 notes)

**Pack v7 (17 Nov 2026): two model changes, same data as pack v6 (D-81 in `docs/DECISIONS.md`).**
- Inflation Adjusted: at 1 and 3 months the seasonal index is measured against a centred 13-month moving average
  instead of the calendar-year mean (keeps shock years' within-year trend out of the seasonal pattern); at 6 months his
  seasonal index plus a previous-harvest-fall signal (forecasts made Feb to Jul). `src/analyst_forecast.py` runs his
  model twice with these options; `--model v6` gives his model unchanged.
- GRU: at 3 and 6 months the forecast is the geometric mean of three GRUs reading 6, 9 and 12 months of history
  (`src/gru_lookback_ensemble.py`); 1 month is the production GRU as before.

| Joint forecast, average error / direction right | 1 month | 3 months | 6 months |
|---|---|---|---|
| Pack v6 | 6.45% / 71.8% | 14.65% / 73.9% | 18.13% / 72.3% |
| **Pack v7** | **6.44% / 71.8%** | **14.27% / 76.1%** | **17.60% / 73.6%** |

Inputs (prices to October 2026, GRU cut 2026-09-01, analyst inputs) are pack v6's, unchanged. Files new in v7:
`configs/build3_monthly_fxdaily_gapfilled_pit_parity_lb{9,12}.yaml`; `outputs/production_monthly_parity_serving_lb{9,12}/`
(trained, cut 2026-09-01); `outputs/d75_monthly_parity_pit_lb{9,12}/h{3,6}/` (backtests);
`outputs/d75_monthly_parity_pit_lbens/` (ensemble backtest, read by `joint_forecast.py` and
`joint_production_checks.py`); `outputs/gru_lookback_ensemble/predictions/2026-11-17.csv` (live ensemble GRU).
Changed: `vendor/analyst_v4/v2_models.py` (two options, off by default), `src/analyst_forecast.py`,
`src/analyst_inputs.py`, `src/analyst_truncation_test.py`, `src/joint_forecast.py` and `src/joint_production_checks.py`
(GRU backtest folder), `recreation/verify_recreation.py` and `recreation/expected/`. The live joint forecast is
`recreation/expected/joint_predictions_2026-11-17.csv` (supersedes pack v6's of 11 Nov).

Pack v6 notes follow; where they differ from the above, the above holds.

For the software team. This pack holds the code, data, trained model and expected outputs needed to rebuild the
production forecast end to end and prove it matches, plus the monthly routine the platform has to run.
Owner: Bukunmi (bukunmi@augmentumadvisory.com). Code: `github.com/AGData2026-Work/ForecastModels`, branch
`fewsnet-d78-joint-forecast` at commit `0c1d384`, plus the changes of 9-12 Nov 2026 listed in section 8, which are in
this pack but not yet pushed. `data/` and `outputs/` are not in git.

**Pack v6 (12 Nov 2026): the forecast starts from FEWS NET's October 2026 prices.** FEWS NET published October on
10 Nov (visible from 08:21 UTC). Gap-filled panel v15 differs from pack v5's v14 only in October: FEWS NET values for 9
markets (Biu, Damaturu, Dandume, Ibadan, Kano, Kaura Namoda, Maiduguri, Mubi, Potiskum) replace the stand-ins or blanks;
Giwa and Saminaka, which FEWS NET does not report, keep their stand-ins. Every market now starts from October, so no
market needs `--gru-fallback`. The analyst's inputs gain October (white from the panel, yellow, sorghum and weekly
quotes from FEWS NET's October release; confirmed by the owner on 12 Nov) and five Kano yellow weekly quotes FEWS NET
added to September. The trained GRU, weekly drivers, CBN rate and import parity are unchanged from v5, so are the
backtests and production checks (their targets end before October). Pack v5's October stand-in forecast (6 Nov) is
superseded.

**What changed in pack v4 / v5 (6 Nov), still current.** Inputs other than the October prices are as of 6 Nov 2026
(FEWS NET published September on 3 Nov):
- prices: FEWS NET's revised July and August 2026 values and its published September values (panel v13);
- rainfall and crop greenness (NDVI), which had been carried forward from June and May 2026, refreshed to September;
- diesel (FEWS NET September), the CBN daily rate (to 5 Nov) and the import parity (August and September world maize
  price from FRED instead of NADIH's provisional figures);
- the GRU retrained on its 3-month cadence (cut 2026-09-01) and its backtests rerun on the refreshed data;
- the analyst's inputs updated for July (revised), August (revised) and September, confirmed by the owner;
- 1-month ranges from each market's own past misses (owner decision D-80); 3 and 6 months unchanged.
Decision log entries of 4-6 Nov 2026 in `docs/DECISIONS.md` give the detail and every count.

**No Excel workbook is opened, edited or needed anywhere in the run.** The analyst's model reads plain CSV files in
`data/analyst_inputs/`, updated each month by a script from the sources.

## 1. What the production forecast is

Wholesale white maize price, NGN per kg, 1, 3 and 6 months ahead, for the 11 FEWS NET markets with a recent price.
Made monthly, dated the 15th of the month after the latest price month (here: from October 2026, FEWS NET for 9
markets and stand-ins for Giwa and Saminaka).

```
FEWS NET prices (+ fills) ──> gap-filled panel ──> monthly panel ──> GRU (7 trained runs, median) ──┐
HDX rainfall, NDVI; FEWS NET diesel ──> weekly drivers ──┘                                          ├─> combine ──> joint forecast + 80% / 90% ranges
analyst's inputs (CSV) ─────> Inflation Adjusted model (his code, re-learns its weights) ───────────┘
```

- **GRU** (`configs/build3_monthly_fxdaily_gapfilled_pit_parity.yaml`): a neural network reading each market's last 6
  months of price, its supply market's price, diesel, rainfall, NDVI, time of year, prices a year earlier, the CBN daily
  naira rate and the gap to the landed cost of imported maize. The trained model is shipped
  (`outputs/production_monthly_parity_serving/models/cut_2026-09-01/seed_0..6.pt`, trained on windows whose last target
  is August 2026 or earlier); the live forecast is the median of its 7 runs.
- **Inflation Adjusted** (`vendor/analyst_v4/`, the analyst's code, unchanged): each month it re-learns, from past data
  only, the weights of about a dozen signals. 1 month: his feature model. 3 and 6 months: his import switch. Run "as
  published" by `src/analyst_forecast.py --inputs data/analyst_inputs` (headline inflation lagged one month). See
  `recreation/ANALYST_MODEL_INPUTS.md`.
- **Joint forecast** (`src/joint_forecast.py`): our latest price x weighted geometric mean of the two models' expected
  changes, `p0 * (gru / p0_gru)^(1 - w) * (analyst / p0_analyst)^w` (pack v8: w = 0.5; pack v8.1: w = 0.75 / 0.50 / 0.25, D-83). Ranges: quantiles of the joint forecast's own past misses (every
  forecast whose outcome was known by the forecast date). At 1 month, the market's own misses (at least 24, else all
  markets'); at 3 and 6 months, all markets' misses pooled (D-80). Column `range_method` says which. Fallback: if the
  analyst's model has no forecast for a market, publish the GRU alone and flag it in `note`. Markets with no price in
the latest month keep their forecast from the earlier month: `live --gru-fallback <earlier GRU file>`, flagged in
`note`.

Track record on shared forecasts, Jan 2017 to Sep 2026 targets (average error, % of the actual price):

| | 1 month | 3 months | 6 months |
|---|---|---|---|
| Joint forecast (v8) | 6.40% | 13.70% | 17.13% |
| GRU alone (ensemble at 3 and 6 months) | 7.65% | 14.91% | 19.13% |
| Inflation Adjusted alone (v8) | 6.69% | 13.95% | 17.72% |
| "No change" | 8.33% | 18.22% | 23.80% |

80% range, share of prices inside (all years / Oct 2024 to Sep 2026), v8: 1 month 82.8% / 82.6%; 3 months 82.9% / 74.1%;
6 months 83.3% / 55.9%. Full checks: `recreation/expected/1_d45_and_accuracy.csv`, `2_direction_bias.csv`,
`3_ranges.csv`.

## 2. Set up

Python 3.9 (tested on 3.9, macOS, CPU only).

```
python3.9 -m venv .venv
.venv/bin/pip install -r requirements.txt            # torch, numpy, pandas, pyarrow, pyyaml, openpyxl, scikit-learn, lxml
```

`recreation/pip_freeze_20261029.txt` lists the exact versions of the reference machine (unchanged since v3). Run every
command from the pack root.

## 3. Prove the recreation (one command)

```
.venv/bin/python recreation/verify_recreation.py
```

Ten stages (25 checks), each must print PASS (about 8 minutes): unit tests; gap-filled panel v15 rebuilt from
`sources/`; monthly panel and grid; GRU live forecast from the three shipped models (lookback 6, 9, 12) and their ensemble, and the ensemble
backtest rebuilt from the three backtests; Inflation Adjusted forecasts (v7) from the CSV inputs; joint forecast with ranges (11 markets from October); backtest and production checks;
look-ahead truncation test of the analyst's code; the monthly input update for Jul-Oct 2026 from the sources (every cell
equal, forecasts reproduced); the weekly drivers
rebuilt from the HDX rainfall and NDVI extracts and FEWS NET diesel. Tolerance: relative difference 1e-5. Reference
result on the build machine, from a clean copy of this pack: `recreation/verify_reference_run.txt`.

## 4. The monthly routine the platform must run

Trigger: FEWS NET has published last month's prices. Forecast date: the 15th.

0. **Check FEWS NET properly.** Query the API one month per request, with a cache-busting parameter, monthly and weekly
   (`src/fewsnet_monitor.py`; on 4 Nov a multi-month request came back one month short). Then re-check the last six
   months against the export the panel reads: FEWS NET edits recent months in place without changing their dates
   (July and August 2026 were found this way): `src/fewsnet_revision_check.py --first <6 months back> --last <latest>
   --ours <export.xlsx> --raw <parquet> --out <dir>`. Any change goes into the export before step 1.
1. **Prices.** Rebuild the gap-filled panel, then the monthly panel:
   ```
   src/build_gapfilled_panel.py --dl sources --out <panel.xlsx> --through <YYYY-MM> --extra-standins \
       --extra-2026 <collector file> --afex-maize <AFEX maize file> --afex-chat <old-crop overrides csv> \
       --fews-export <FEWS NET export with revisions> --fews-monthly-extra <months published after the export>
   src/build_monthly_gapfilled.py --filled <panel.xlsx> --published --last-month <YYYY-MM> --weekly-drivers <step 2 file>
   ```
   Section 7 lists the files this pack used. Stand-in month (FEWS NET not yet out): `--through <month>` and the fill
   sources' quotes for that month give stand-ins for the markets they cover; the others drop out of that month's GRU
   forecast and are published from the previous month with `--gru-fallback`. The October stand-in import parity row
   carries September's world maize price and freight (FRED has no October yet) with the CBN October mean rate. `--afex-chat` takes the overrides CSV extracted from the AFEX
   WhatsApp export (`src/afex_chat.py`); the export itself holds members' names and numbers and is not shipped.
2. **Weekly drivers** (`src/climate_refresh.py`, its docstring has the detail). Read the WFP rainfall (`rfh`) and NDVI
   (`vim`) state-level dekadal files from HDX (`nga-rainfall-subnational`, `nga-ndvi-subnational`; HDX answers scripted
   downloads normally since 9 Nov 2026; before that they returned HTTP 202 and no body), keep `adm_level` 1, then:
   `climate_refresh.py sheets` (rainfall from the first month still held as CHIRPS preliminary, final dekads only; NDVI
   new dekads appended), `tools/climate/src/climate_assignment.py --end <last week>`, and `climate_refresh.py drivers`
   (climate from the replaced month on, plus FEWS NET diesel for the new month).
3. **Other GRU inputs.** CBN daily rate (`src/fetch_cbn_fx.py`); import parity: NADIH's file (`src/build_import_parity.py`),
   with the world maize price for any month where it differs from FRED (`PMAIZMTUSDM`, the IMF series NADIH uses)
   replaced by FRED's published value. Point `fx_daily_path` and `features.parity_path` in the config at the new files.
4. **GRU.** Monthly: `src/predict.py --run-dir outputs/production_monthly_parity_serving`. Every 3 months (cuts 1 Dec,
   1 Mar, 1 Jun, 1 Sep), retrain: `src/run.py --config configs/build3_monthly_fxdaily_gapfilled_pit_parity.yaml --kind
   GRU --convention unconditional --require-horizons 1 --save-latest-cut-models --serving-cut <cut date> --out <new
   serving dir>`, and the three backtests (`--require-horizons 1`, `3`, `6` into `outputs/d75_monthly_parity_pit/h{1,3,6}`).
   `--serving-cut` fits the latest cut although the month after it has no outcome yet. About 20 minutes on CPU. Promote
   only after comparing the new forecast with the previous one.
   **Pack v7: do the same for lookbacks 9 and 12** (`configs/build3_monthly_fxdaily_gapfilled_pit_parity_lb{9,12}.yaml`):
   a serving model each (`--out outputs/production_monthly_parity_serving_lb{9,12}`) and backtests at 3 and 6 months
   (`--require-horizons 3`, `6` into `outputs/d75_monthly_parity_pit_lb{9,12}/h{3,6}`), then rebuild the ensemble
   backtest: `src/gru_lookback_ensemble.py backtest --runs outputs/d75_monthly_parity_pit outputs/d75_monthly_parity_pit_lb9
   outputs/d75_monthly_parity_pit_lb12 --out outputs/d75_monthly_parity_pit_lbens`. Monthly: `predict.py` on all three
   serving folders, then `src/gru_lookback_ensemble.py live --files <lookback 6 file> <lookback 9 file> <lookback 12 file>
   --out outputs/gru_lookback_ensemble/predictions/<today>.csv`; that file is the GRU forecast of step 6. Note: on CPU, rerunning training gives forecasts that
   differ by small amounts from run to run (one seed now and then stops at a different epoch; seen as up to 3% on
   single old forecasts, no change in accuracy); the shipped checkpoints make the live forecast exactly reproducible.
5. **Inflation Adjusted.** (a) Pull FEWS NET weekly white and yellow (`src/fetch_fewsnet_weekly.py`, `--product
   yellow`) and the FEWS NET monthly rows. (b) Append one row to `data/analyst_inputs/manual_monthly.csv`: NBS headline
   and food inflation (% month on month), `cpi` (his index, extended by the headline rate) and `fx_parallel` (street
   rate). These are the only values a person enters; the owner confirms them. (c) White maize prices: from the
   production panel of step 1 (owner decision, 6 Nov 2026; the data team's consolidated file lagged FEWS NET's release
   and revisions), written in the consolidated file's layout (sheet `Data`: market_name, period_start, period_type
   month, value, is_estimate). (d) `src/analyst_inputs_update.py --months <YYYY-MM> [previous months if revised]
   --consolidated <white prices xlsx> --weekly-white ... --weekly-yellow ... --fewsnet-monthly ... --cbn ... --parity
   ...` (run with `--check` first). (e) `src/analyst_forecast.py --inputs data/analyst_inputs --out
   outputs/joint_forecast/analyst_forecasts.csv`.
6. **Combine.** `src/joint_forecast.py live --analyst outputs/joint_forecast/analyst_forecasts.csv --gru <step 4 ensemble file>
   --out outputs/joint_forecast/predictions/<today>_internal.csv --client-out outputs/joint_forecast/predictions/<today>_client.csv`
   (pack v8.1: the client file is the one delivered).
7. **Publish** the joint forecast and ranges; after the next FEWS NET release, score last month's forecasts
   (`src/joint_forecast.py evaluate`, `src/joint_production_checks.py`).

Failure rules: if step 5 is late, publish the GRU forecast, say so, and score it separately; never build the joint
forecast from one model. If a market's `note` says the starting prices differ by more than 1%, check the fills.

## 5. Output schema: `outputs/joint_forecast/predictions/<date>.csv`

| Column | Meaning |
|---|---|
| market, origin, h | FEWS NET market; latest price month (YYYY-MM-01); horizon in months (1, 3, 6) |
| origin_price_gru, origin_price_analyst, origin_price_gap_pct | each model's starting price, NGN/kg, and their gap |
| gru, inflation_adjusted | each model's forecast, NGN/kg |
| joint | **the published forecast**, NGN/kg |
| lo80, hi80, lo90, hi90 | 80% and 90% range, NGN/kg |
| range_method | "own market" (1 month) or "pooled" (3 and 6 months, or a market with fewer than 24 past misses) |
| (origin) | may differ by market when one has no latest-month price (`note` says so); here Oct 2026 for all 11 |
| n_past_misses | past forecasts behind the ranges |
| note | blank, or why a row needs attention (no analyst forecast; starting prices differ) |

## 6. Known limits (accepted by the owner)
- Giwa and Saminaka start from stand-ins (AFEX and collector quotes scaled to FEWS NET's level). In October the 8
  stand-ins of pack v5 were off FEWS NET's later values by 12% on average.
- FEWS NET publishes each month 1 to 5 weeks after month end (Sep 2026 on 3 Nov, Oct on 10 Nov); the API and a free FDW
  login show nothing earlier (tested 11 Nov). The forecast date follows the release, not a fixed 15th.
- Sep-Oct 2026 prices rose where they normally fall about 18% (seasonal index, `src/seasonal_index.py`); forecasts
  that lean on the usual post-harvest pattern may sit low.
- 6-month ranges under-cover in a falling market (Oct 2024 to Sep 2026: 57% inside the 80% range; misses below).
- 1-month accuracy against "no change" in Oct 2024 to Sep 2026 (6.2% better) is not significant (D-45 not passed for
  that period; passed for all years and at 3 and 6 months).
- Four values a month are entered by hand (NBS headline and food inflation, CPI index extension, street naira rate).
- Seven markets' diesel has been carried forward since the NBS state series ended in Sep 2024; only FEWS NET's 9 markets
  have current diesel.
- Four markets (Gombe, Gujungu, Gwandu, Lagos) have had no price since Jan 2025: trained on, not forecast. Giwa and
  Saminaka start from filled prices.
- The GRU's loader still opens `data/external/fx_rate.xlsx` and `inflation.xlsx`; with the production feature set they
  do not change the forecast (checked 30 Oct).

## 7. What is in this pack

| Path | Contents |
|---|---|
| `src/`, `configs/`, `tests/`, `vendor/`, `docs/`, `requirements.txt` | the repo at commit 0c1d384 plus the unpushed changes of section 8 (GARCH work and local-only notes excluded) |
| `data/` | production monthly panel and grid (through Oct 2026: FEWS NET for 9 markets, stand-ins for Giwa and Saminaka), weekly drivers (`..._v20261106` and the input it was built from, `..._rev20261106`), the analyst's CSV inputs (Jan 2015 to Oct 2026) |
| `data/external/` | CBN daily rate to 5 Nov 2026; import parity with FRED Aug/Sep and an October stand-in row; HDX rainfall and NDVI extracts (`hdx_20261106/`, with the checksummed text the browser returned); the GRU's two inert spreadsheets |
| `sources/` | the files gap-filled panel v15 is built from (FEWS NET export v3 with the Jul/Aug revisions, FEWS NET Sep and Oct 2026 monthly, FEWS NET weekly feed, AFEX, the collector file to 29 Oct 2026 (rebuilt: its October rows came from a CSV no longer on the build machine and were recovered from the 4 Nov session record), NAERLS, other source, AFEX chat overrides) and panel v15 itself |
| `sources/analyst_inputs/` | sources of the Jul-Oct 2026 input update: FEWS NET weekly white and yellow and monthly rows (pulled 11 Nov), the white prices from panel v15, FEWS NET monthly rows Jul-Sep pulled 6 Nov (stage 10's September diesel), the NADIH import-intelligence workbook v6 |
| `tools/climate/` | `climate_assignment.py` from the original Maize-Forecasting project with its config and the source sheets as of 11 Aug 2026 (stage 10 rebuilds the refreshed sheets from the HDX extracts) |
| `outputs/production_monthly_parity_serving/` | the trained GRU (cut 2026-09-01, 7 checkpoints, metadata) and its forecasts: from Oct 2026 FEWS NET (`predictions/2026-11-11.csv`, production) and pack v5's from Oct stand-ins and Sep 2026 (`2026-11-06_origin2026-{10,09}.csv`, superseded) |
| `outputs/d75_monthly_parity_pit/h{1,3,6}/` | GRU backtest forecasts per run and per seed, used by the joint backtest, ranges and checks |
| `recreation/expected/` | the outputs every stage must reproduce |
| `recreation/verify_recreation.py`, `verify_reference_run.txt` | the one-command check and its reference result |
| `MANIFEST.sha256` | checksum of every file |

## 8. Code changes since commit 0c1d384 (unpushed)

Pack v7 (17 Nov 2026): see the top of this file and D-81; none of the v7 changes is pushed yet.

`src/run.py`: `--recursive-nowcast` (release-lag experiment; off by default, the normal run is unchanged: with the true
price fed in it reproduces the normal forecasts exactly, 357 of 357). `src/climate_refresh.py`: docstring only (HDX
serves scripted downloads again). New, analysis only, none feeds the production forecast: `src/fewsnet_full_pull.py`
(full FEWS NET maize pull), `src/fewsnet_auth_compare.py` (public vs FDW login; asks for the login in the terminal and
keeps it in memory), `src/seasonal_index.py`, `src/score_oct2026.py`, `src/score_h2_gru.py`, `src/score_releaselag.py`,
`src/patterns_2month.py`, `src/dandume_upstream.py`, `src/rainfall_nadih_extend.py`, `src/range_bias_shift.py`; configs in
`configs/_checks/` for the 2-, 4- and 7-month horizon checks. Changes before 0c1d384 are in git.
