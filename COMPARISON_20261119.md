# Pack v8 recreated with the owner's weights: comparison with today's production (19 Nov 2026)

## What differs between pack v8 and the project today

The project (`20260818_Maize_RNN_GRU_Challenger_Rebuild_v1`, commit 0c1d384 plus uncommitted work) is at pack v6 level.
Pack v8 adds:

| Gap | Pack v8 | Project today |
|---|---|---|
| GRU at 3 and 6 months | geometric mean of lookback 6, 9, 12 GRUs (`src/gru_lookback_ensemble.py`, configs `..._lb9/_lb12`, serving models and backtests) | lookback 6 only |
| Analyst model | `--model v8`: 13-month moving-average seasonal index (1, 3 months), previous-harvest fall (6 months), fertiliser cost, farmer holding, land-border closure flag | v6, his model unchanged |
| New data | `data/external/20261118_NADIH_AfricaFertilizer_...csv`, `20261118_LandBorderClosures_v1.csv` | absent |
| Blend | flat 50/50 | 50/50 in code; owner weights 0.75 / 0.50 / 0.25 (analyst, by horizon) in the 18 Nov weights check and one-pager only |

The project has things the pack does not (weekly exit, real-weekly, GARCH, AFEX weekly experiments); none feeds production.

## What was done here

1. Pack v8 rebuilt in this folder with the project's own `.venv` (same versions as the pack's pip freeze):
   `recreation/verify_recreation.py`, **25 of 25 checks pass** (`recreation/verify_run_20261119.txt`).
2. Owner weights made the production blend: `src/joint_forecast.py` `ANALYST_WEIGHT = {1: 0.75, 3: 0.50, 6: 0.25}`;
   joint = p0 x (GRU change)^(1-w) x (analyst change)^w. Used by `evaluate`, `live` and the ranges (past misses are the
   weighted joint's own), and by `src/joint_production_checks.py`. `--weights 0.5 0.5 0.5` reproduces pack v8 and the
   verify script now passes it. Tests: 62 pass (4 new on the weights).
3. October 2026 targets at 3 and 6 months: the shipped backtests stop at Sep 2026, so cuts 2026-03-01 and 2026-06-01
   were rerun for lookbacks 6, 9, 12 (`outputs/oct2026_extend/`). On every overlapping pair they equal the shipped
   backtests exactly (relative difference 0), so only the 9 October rows per run are new.
4. Today's analyst forecasts regenerated from the same inputs with `--model v6`: identical to the project's
   `outputs/joint_forecast/analyst_forecasts.csv` (4,903 of 4,903 rows).
5. Live forecast with the owner weights: `outputs/joint_forecast/predictions/2026-11-19_ownerweights.csv` (from Oct 2026,
   11 markets). Checks: `outputs/joint_forecast/production_checks_ownerweights/`.

## Results (MAPE %, average error as % of actual; identical pairs for every row)

Source: `outputs/compare_today_v8/summary.csv` (`src/compare_today_v8.py`).

### All years (targets Jan 2017 to Sep 2026; n = 1,459 / 1,387 / 1,297)

| | 1 month | 3 months | 6 months |
|---|---|---|---|
| Today, 50/50 | 6.45 | 14.65 | 18.13 |
| Today, owner weights | 6.36 | 14.65 | 18.57 |
| Pack v8, 50/50 | 6.40 | 13.70 | **17.13** |
| **v8 rebuild, owner weights** | **6.31** | **13.70** | 17.81 |
| No change | 8.33 | 18.22 | 23.80 |

Direction right, v8 owner weights: 73.1 / 77.6 / 73.9% (today owner weights 72.7 / 73.9 / 72.6%).
Diebold-Mariano, v8 owner weights vs today owner weights: p < 0.01 at every horizon (v8 better).
v8 owner weights vs v8 50/50: 1 month p = 0.02 (owner better); 6 months p < 0.01 (**50/50 better**); 3 months identical.

### Past two months (targets Sep and Oct 2026; 9 FEWS NET markets x 2 months, n = 18 per horizon)

| | 1 month | 3 months | 6 months |
|---|---|---|---|
| Today, 50/50 | 5.19 | 10.26 | 14.58 |
| **Today, owner weights** | **4.56** | **10.26** | **14.14** |
| Pack v8, 50/50 | 5.38 | 10.86 | 16.18 |
| v8 rebuild, owner weights | 4.75 | 10.86 | 15.60 |
| No change | 5.35 | 4.15 | 17.28 |

### Direction right (% of forecasts that called up vs down correctly; higher is better)

Direction = sign(forecast - our origin price) equals sign(actual - our origin price). Same pairs as the MAPE tables.
"No change" is left out: it forecasts no move, so it only scores when the price did not move (0 to 6%).

| | All years 1m / 3m / 6m | Oct 2024 to Sep 2026 1m / 3m / 6m | Sep-Oct 2026 1m / 3m / 6m |
|---|---|---|---|
| Today, 50/50 | 71.8 / 73.9 / 72.3 | 59.4 / 69.4 / 80.4 | 50.0 / 33.3 / 66.7 |
| Today, owner weights | 72.7 / 73.9 / 72.6 | **61.9** / 69.4 / 80.4 | **72.2** / 33.3 / 61.1 |
| Pack v8, 50/50 | 72.5 / **77.6** / **73.9** | 58.1 / **73.5** / **81.8** | 38.9 / 33.3 / 66.7 |
| v8 rebuild, owner weights | **73.1** / **77.6** / **73.9** | 58.7 / **73.5** / **81.8** | 66.7 / 33.3 / 66.7 |
| GRU alone (today / v8) | 64.2 / 72.0-74.0 / 73.2-73.8 | | 33.3 / 27.8-33.3 / 61.1-66.7 |
| Analyst alone (today / v8) | 71.5-71.7 / 73.0-76.3 / 68.4-71.5 | | 61.1 / 27.8-33.3 / 50.0-55.6 |

n: all years 1,459 / 1,387 / 1,297; Oct 2024 on 155 / 147 / 143; Sep-Oct 2026 18 each (one forecast = 5.6 points).

## Reading it

- **Owner weights vs 50/50.** At 1 month they win in every set (all years, Oct 2024 on, Sep-Oct 2026) for both today's
  models and v8; the weight scan on the v8 backtest puts the best analyst weight at 0.62 to 0.75, so 0.75 is at the
  optimum. At 6 months they win in Sep-Oct 2026 (n = 18) but **lose over all years with v8, significantly**: v8's analyst
  model improved most at 6 months (17.72% alone vs 19.13% for the GRU ensemble), so leaning 0.75 on the GRU now gives
  that gain away. The scan puts the best 6-month analyst weight at 0.5 to 0.62 in every period checked (all years,
  2019-24, Oct 2024 on); 0.25 is worse in all three. This scan is in-sample, so treat the exact best value loosely.
- **v8 vs today.** Over all years v8 is better at every horizon, most at 3 months (14.65 -> 13.70). In the last two
  months v8 is slightly worse at every horizon (by 0.2 to 1.5 points on 18 forecasts each), which is within what one
  unusual season can do: Sep-Oct 2026 prices rose where they normally fall about 18%.
- **3 months, last two months:** every model loses badly to "no change" (10 to 11% vs 4.2%). Weights do not touch this;
  it is the missed post-harvest fall.

## Caveats

- The one-pager's Sep-Oct 1-month figure (4.22%) used the forecasts as published on 12 Oct and 6 Nov. That has no v8
  counterpart, so here every system uses the backtest pair on revised data (today, owner weights: 4.56%). The 3- and
  6-month Sep-Oct figures equal the one-pager's (10.26%, 14.14%).
- n = 18 per horizon for the last two months: one market-month moves MAPE by about 0.3 points. No significance test
  is meaningful at that size.
- Ranges with the owner weights are rebuilt from the weighted joint's own past misses; 1-month 80% coverage 83.9%
  all years, 85.2% Oct 2024 to Aug 2026.

## Real-time replay of v8 at 1 month (added 19 Nov)

`src/realtime_replay.py`, output `outputs/realtime_replay/`. v8 rerun as if published on 12 Oct (origin Aug, 12 Oct
panel vintage) and 6 Nov (origin Sep), inputs cut off after the origin. The published GRU forecast is reused (same
1-month GRU in both). Check: v6 rerun on these inputs is within 0.1 to 1.1% of the published Inflation Adjusted
forecast (analyst inputs were updated on 11 Nov after publication), so this is a close replay, not an exact one.
Owner weights. This is still a backtest in the strict sense: v8 did not exist on those dates.

| 1 month, Sep-Oct 2026 | MAE (NGN/kg) | MAPE (%) | Direction right Sep / Oct |
|---|---|---|---|
| Today, as published | 15.20 | 4.22 | 7/9, 8/9 |
| v8, real-time replay | 16.00 | 4.43 | 7/9, 7/9 |
| v8, replay with the 11 Nov input update removed | 16.13 | 4.46 | 7/9, 8/9 |
| No change | 18.83 | 5.22 | |

The one October miss that differs (Ibadan, Bodija) is a forecast within about 1 NGN/kg of the 450 origin price.

## Analyst-weight grid, 0.0 to 1.0 in 0.1 steps (added 20 Nov)

`src/weight_grid.py`, output `outputs/weight_grid/` (grid.csv has every weight in every period). Best = lowest MAPE
over all years, picked separately per horizon and system.

| Analyst weight 1m / 3m / 6m | Today | v8 |
|---|---|---|
| Owner | 0.75 / 0.50 / 0.25 | 0.75 / 0.50 / 0.25 |
| Best, all years | 0.7 / 0.4 / 0.5 | 0.7 / 0.6 / 0.6 |
| Walk-forward picks 2019 to 2026 | 0.6-0.7 / 0.3-0.4 / 0.5-1.0 | 0.5-0.7 / 0.5-0.6 / 0.5-0.9 |

| MAPE % 1m / 3m / 6m | All years | Oct 2024 to Sep 2026 | Sep-Oct 2026 (backtest) |
|---|---|---|---|
| Today, owner | 6.36 / 14.65 / 18.57 | 6.45 / 15.57 / 24.66 | 4.56 / 10.26 / 14.14 |
| Today, best | 6.34 / 14.63 / 18.13 | 6.44 / 15.88 / 24.05 | 4.67 / 10.78 / 14.58 |
| v8, owner | 6.32 / 13.70 / 17.80 | 6.45 / 15.10 / 24.60 | 4.75 / 10.86 / 15.60 |
| v8, best | 6.29 / 13.64 / 17.06 | 6.46 / 14.78 / 22.78 | 4.86 / 10.56 / 16.40 |

v8 best vs v8 owner (Diebold-Mariano, all years): 1m p = 0.37, 3m p = 0.51, 6m p < 0.001. v8 best vs today best:
p <= 0.001 at every horizon. Walk-forward (weights re-picked each year on past data only, scored 2019 to Sep 2026),
v8 MAPE: walk-forward 6.36 / 13.46 / 17.08, owner 6.35 / 13.53 / 17.28, 50/50 6.46 / 13.53 / 16.85.
1 month as published / replayed (Sep-Oct 2026): today owner 4.22, today best 4.36, v8 owner 4.43, v8 best 4.55.

## Production weights changed to 0.75 / 0.60 / 0.60 (20 Nov, owner decision)

`src/joint_forecast.py` ANALYST_WEIGHT = {1: 0.75, 3: 0.60, 6: 0.60}; tests updated (62 pass). Live forecast
`outputs/joint_forecast/predictions/2026-11-20_weights_075_06_06.csv` (1 month unchanged; 3 months 0 to +1.5%;
6 months -1.7 to -9.4% against the 0.25 version). Checks: `outputs/joint_forecast/production_checks_weights_075_06_06/`.

Direction right (`src/direction_compare.py`, `outputs/direction_compare/summary.csv`), % 1m / 3m / 6m:

| | All years | Oct 2024 to Sep 2026 | Sep-Oct 2026 backtest (of 18) |
|---|---|---|---|
| Today, earlier 0.75/0.5/0.25 | 72.7 / 73.9 / 72.6 | 61.9 / 69.4 / 80.4 | 13 / 6 / 11 |
| Today, new 0.75/0.6/0.6 | 72.7 / 74.3 / 71.4 | 61.9 / 69.4 / 79.0 | 13 / 6 / 12 |
| v8, earlier 0.75/0.5/0.25 | 73.1 / 77.6 / 73.9 | 58.7 / 73.5 / 81.8 | 12 / 6 / 12 |
| v8, new 0.75/0.6/0.6 | 73.1 / 77.0 / 73.5 | 58.7 / 70.7 / 81.8 | 12 / 6 / 11 |
| v8, 50/50 | 72.5 / 77.6 / 73.9 | 58.1 / 73.5 / 81.8 | 7 / 6 / 12 |

The new weights trade a little direction at 3 and 6 months (v8 all years -0.6 and -0.4 points, 8 and 6 forecasts of
about 1,300) for lower error (MAPE 13.70 -> 13.64, 17.80 -> 17.06).

## Direction with a 1% cushion, official FEWS NET prices only (added 20 Nov)

`src/direction_cushion.py`, `outputs/direction_cushion/summary_cushion1.csv`. Both systems at analyst weights
0.75 / 0.50 / 0.25. Pairs kept only where origin and target prices are both FEWS NET observed (no fills or stand-ins).
Strict = sign of forecast move equals sign of actual move. Cushion: an actual move under 1% either way is either left
out ("drop") or counted as right ("free").

| Direction right %, 1m / 3m / 6m | Strict | 1% cushion, drop | 1% cushion, free |
|---|---|---|---|
| All years, Today | 72.8 / 74.1 / 73.0 | 78.9 / 75.4 / 74.9 | 81.9 / 76.5 / 75.9 |
| All years, v8 | 73.3 / 77.9 / 74.2 | 79.2 / 79.2 / 76.3 | 82.2 / 80.1 / 77.2 |
| Oct 2024 to Sep 2026, Today | 63.1 / 70.7 / 83.9 | 73.3 / 73.5 / 84.4 | 78.5 / 75.0 / 84.7 |
| Oct 2024 to Sep 2026, v8 | 60.4 / 76.4 / 84.7 | 70.0 / 79.5 / 85.2 | 75.8 / 80.7 / 85.4 |
| Sep-Oct 2026 1m as published / replay, Today | 15/18 | 13/15 | 16/18 |
| Sep-Oct 2026 1m as published / replay, v8 | 14/18 | 12/15 | 15/18 |
| Sep-Oct 2026 backtest, Today (of 18) | 13 / 6 / 11 | 12/15 / 5/15 / 11/18 | 15 / 8 / 11 |
| Sep-Oct 2026 backtest, v8 (of 18) | 12 / 6 / 12 | 11/15 / 5/15 / 12/18 | 14 / 8 / 12 |

Moves under 1%: all years 205 of 1,453 at 1 month, 64 of 1,380 at 3, 52 of 1,291 at 6.

### Same with a 0.5% cushion (`outputs/direction_cushion/summary_cushion0.5.csv`)

| Direction right %, 1m / 3m / 6m | Strict | 0.5% cushion, drop | 0.5% cushion, free |
|---|---|---|---|
| All years, Today | 72.8 / 74.1 / 73.0 | 77.2 / 75.1 / 74.3 | 79.1 / 75.7 / 75.0 |
| All years, v8 | 73.3 / 77.9 / 74.2 | 77.8 / 78.9 / 75.6 | 79.6 / 79.5 / 76.2 |
| Oct 2024 to Sep 2026, Today | 63.1 / 70.7 / 83.9 | 72.4 / 72.9 / 84.4 | 76.5 / 74.3 / 84.7 |
| Oct 2024 to Sep 2026, v8 | 60.4 / 76.4 / 84.7 | 70.1 / 78.9 / 85.2 | 74.5 / 80.0 / 85.4 |
| Sep-Oct 2026 1m as published / replay, Today | 15/18 | 13/15 | 16/18 |
| Sep-Oct 2026 1m as published / replay, v8 | 14/18 | 12/15 | 15/18 |

Moves under 0.5%: all years 121 of 1,453 at 1 month, 36 of 1,380 at 3, 34 of 1,291 at 6.

### MAE and MAPE on the same official-FEWS-NET-only pairs (weights 0.75 / 0.50 / 0.25)

| 1m / 3m / 6m | MAE Today (NGN/kg) | MAE v8 | MAPE Today (%) | MAPE v8 |
|---|---|---|---|---|
| All years | 15.99 / 36.94 / 49.28 | 15.68 / 34.19 / 47.70 | 6.33 / 14.62 / 18.47 | 6.29 / 13.63 / 17.71 |
| Oct 2024 to Sep 2026 | 23.24 / 56.74 / 91.87 | 23.27 / 53.38 / 88.99 | 6.20 / 15.28 / 23.97 | 6.20 / 14.48 / 23.96 |
| Sep-Oct 2026 backtest | 16.20 / 37.84 / 52.30 | 17.00 / 40.04 / 57.65 | 4.56 / 10.26 / 14.14 | 4.75 / 10.86 / 15.60 |
| Sep-Oct 2026 1m published / replay | 15.20 | 16.00 | 4.22 | 4.43 |
| No change (all years) | 21.74 / 50.66 / 71.88 | | 8.32 / 18.22 / 23.80 | |

### 0.1% cushion on direction, MAE and MAPE (`outputs/direction_cushion/summary_cushion0.1.csv`)

Direction: actual moves within +/-0.1% are flat (drop or free, as above). MAE / MAPE: an error within 0.1% of the actual
price counts as 0 and larger errors lose that band. Official FEWS NET prices only; weights 0.75 / 0.50 / 0.25.

| 1m / 3m / 6m | Direction drop % | Direction free % | MAE (NGN/kg) | MAPE % |
|---|---|---|---|---|
| All years, Today | 75.9 / 74.8 / 73.4 | 76.9 / 75.1 / 73.6 | 15.75 / 36.69 / 49.03 | 6.23 / 14.52 / 18.37 |
| All years, v8 | 76.4 / 78.7 / 74.7 | 77.4 / 78.9 / 74.8 | 15.44 / 33.94 / 47.44 | 6.19 / 13.53 / 17.61 |
| Oct 2024 to Sep 2026, Today | 70.7 / 72.6 / 83.9 | 73.8 / 73.6 / 83.9 | 22.84 / 56.35 / 91.46 | 6.10 / 15.18 / 23.87 |
| Oct 2024 to Sep 2026, v8 | 67.7 / 78.5 / 84.7 | 71.1 / 79.3 / 84.7 | 22.87 / 52.99 / 88.58 | 6.10 / 14.38 / 23.86 |
| Sep-Oct 2026 1m published / replay, Today | 14/16 (87.5) | 16/18 (88.9) | 14.84 | 4.12 |
| Sep-Oct 2026 1m published / replay, v8 | 13/16 (81.3) | 15/18 (83.3) | 15.64 | 4.33 |

Flat moves (within 0.1%, almost all an unchanged price): 61 of 1,453 at 1 month, 16 at 3, 8 at 6.

### Per market MAE / MAPE (src/per_market_error.py, outputs/per_market_error/per_market.csv)

Official FEWS NET prices only; weights 0.75 / 0.50 / 0.25; lower of the two in bold.

All years, MAPE %

| Market | n (1m) | 1m Today / v8 | 3m Today / v8 | 6m Today / v8 |
|---|---|---|---|---|
| Biu | 108 | 8.47 / **8.28** | 17.19 / **16.51** | 21.54 / **20.91** |
| Damaturu | 108 | **5.69** / 5.69 | 14.17 / **13.82** | 19.98 / **19.80** |
| Dandume | 92 | 7.98 / **7.85** | 15.79 / **14.59** | **19.40** / 19.43 |
| Giwa | 73 | 7.99 / **7.74** | 16.16 / **14.49** | 18.11 / **17.11** |
| Gombe | 93 | **5.48** / 5.53 | 13.65 / **13.08** | 17.89 / **17.12** |
| Gujungu | 91 | **5.76** / 5.86 | 13.85 / **13.19** | 16.28 / **15.68** |
| Gwandu, Dodoru | 93 | 4.90 / **4.86** | 13.01 / **11.64** | 17.02 / **15.85** |
| Ibadan, Bodija | 88 | **3.84** / 3.95 | 12.71 / **11.93** | 16.99 / **16.52** |
| Kano, Dawanau | 108 | 6.68 / **6.61** | 15.53 / **14.07** | 17.40 / **15.79** |
| Kaura Namoda | 108 | **5.89** / 5.90 | 15.20 / **14.06** | 19.83 / **18.70** |
| Lagos, Mile 12 | 93 | **3.96** / 4.20 | 10.90 / **9.89** | 14.11 / **13.43** |
| Maiduguri | 108 | 5.95 / **5.94** | 12.74 / **12.22** | 17.21 / **16.48** |
| Mubi | 90 | 7.91 / **7.44** | 17.69 / **16.28** | 21.73 / **20.51** |
| Potiskum | 108 | 5.63 / **5.56** | 13.44 / **12.61** | 17.92 / **17.49** |
| Saminaka | 92 | **9.10** / 9.15 | 17.58 / **16.06** | 21.19 / **20.26** |

All years, MAE NGN/kg

| Market | n (1m) | 1m Today / v8 | 3m Today / v8 | 6m Today / v8 |
|---|---|---|---|---|
| Biu | 108 | 18.7 / **18.2** | 37.0 / **34.6** | 48.1 / **46.7** |
| Damaturu | 108 | 13.8 / **13.5** | 35.0 / **33.6** | **48.2** / 48.2 |
| Dandume | 92 | 22.3 / **21.8** | 42.0 / **38.6** | 55.4 / **54.7** |
| Giwa | 73 | 19.6 / **19.0** | 45.3 / **40.6** | 54.7 / **53.0** |
| Gombe | 93 | **12.8** / 12.9 | 33.6 / **31.7** | 47.1 / **45.5** |
| Gujungu | 91 | 14.2 / **14.1** | 34.2 / **32.5** | 44.3 / **43.2** |
| Gwandu, Dodoru | 93 | 12.6 / **12.3** | 32.2 / **29.3** | 46.9 / **44.2** |
| Ibadan, Bodija | 88 | 10.8 / **10.7** | 38.7 / **35.5** | 52.8 / **51.9** |
| Kano, Dawanau | 108 | 17.6 / **17.1** | 39.0 / **35.3** | 47.6 / **43.9** |
| Kaura Namoda | 108 | 16.4 / **16.2** | 37.6 / **35.4** | 50.9 / **49.2** |
| Lagos, Mile 12 | 93 | **10.6** / 10.8 | 28.8 / **25.7** | 41.8 / **39.5** |
| Maiduguri | 108 | 16.4 / **16.2** | 36.6 / **34.9** | 54.4 / **52.9** |
| Mubi | 90 | 22.8 / **21.5** | 51.0 / **45.8** | 65.4 / **62.7** |
| Potiskum | 108 | 14.5 / **14.2** | 33.3 / **31.1** | 44.0 / **43.0** |
| Saminaka | 92 | 17.6 / **17.4** | 33.1 / **30.6** | 40.9 / **40.1** |

Oct 2024 to Sep 2026, the 9 markets with 14 to 16 forecasts per horizon, MAPE %

| Market | n (1m) | 1m Today / v8 | 3m Today / v8 | 6m Today / v8 |
|---|---|---|---|---|
| Biu | 16 | 8.67 / **8.38** | 18.44 / **17.09** | **27.58** / 28.13 |
| Damaturu | 16 | **4.57** / 4.79 | 12.75 / **12.67** | **22.07** / 23.69 |
| Dandume | 16 | **6.69** / 6.80 | 15.31 / **13.61** | **27.03** / 28.56 |
| Ibadan, Bodija | 16 | **2.05** / 2.11 | 11.87 / **10.83** | **19.92** / 20.27 |
| Kano, Dawanau | 16 | **8.13** / 8.44 | 19.26 / **17.91** | 17.31 / **15.28** |
| Kaura Namoda | 16 | **6.70** / 6.88 | **17.15** / 17.23 | 29.49 / **29.21** |
| Maiduguri | 16 | **5.61** / 5.68 | **14.09** / 14.36 | **28.08** / 29.07 |
| Mubi | 16 | 9.30 / **8.73** | 18.96 / **17.05** | 28.54 / **28.35** |
| Potiskum | 16 | **5.60** / 5.66 | 12.06 / **11.52** | 20.03 / **19.33** |

Oct 2024 to Sep 2026, MAE NGN/kg

| Market | n (1m) | 1m Today / v8 | 3m Today / v8 | 6m Today / v8 |
|---|---|---|---|---|
| Biu | 16 | 27.2 / **25.8** | 59.3 / **54.0** | 90.8 / **88.5** |
| Damaturu | 16 | **16.1** / 16.9 | 45.2 / **44.5** | **79.6** / 83.1 |
| Dandume | 16 | **22.8** / 23.7 | 54.4 / **46.9** | **93.4** / 97.9 |
| Ibadan, Bodija | 16 | **10.3** / 10.6 | 54.0 / **47.8** | 91.4 / **91.0** |
| Kano, Dawanau | 16 | **28.4** / 29.3 | 71.5 / **65.2** | 77.1 / **67.9** |
| Kaura Namoda | 16 | **32.9** / 34.0 | **64.1** / 66.8 | 99.2 / **96.4** |
| Maiduguri | 16 | **22.6** / 23.4 | **53.8** / 54.7 | 104.2 / **103.6** |
| Mubi | 16 | 30.3 / **28.2** | 63.6 / **55.7** | 97.9 / **94.6** |
| Potiskum | 16 | **22.9** / 23.1 | 47.1 / **44.7** | 77.2 / **71.8** |

### Sep-Oct 2026 per market, standard 0.1% cushion (src/per_market_sepoct.py, outputs/per_market_sepoct/)

Official FEWS NET prices only; weights 0.75 / 0.50 / 0.25; 2 forecasts per market (Sep and Oct targets). Direction = right / scored (a flat month, move within 0.1%, is left out). Lower error in bold.

**1 month, as published (today) / real-time replay (v8)**

| Market | MAE NGN/kg Today / v8 | MAPE % Today / v8 | Direction Today / v8 |
|---|---|---|---|
| Biu | **14.6** / 16.2 | **4.70** / 5.24 | 1/2 / 1/2 |
| Damaturu | 10.5 / **10.1** | 3.16 / **3.01** | 2/2 / 2/2 |
| Dandume | **11.7** / 13.5 | **3.39** / 3.94 | 2/2 / 2/2 |
| Ibadan, Bodija | **6.4** / 8.9 | **1.41** / 1.97 | 1/1 / 0/1 |
| Kano, Dawanau | 25.8 / **25.4** | 6.23 / **6.09** | 2/2 / 2/2 |
| Kaura Namoda | **11.6** / 13.1 | **3.11** / 3.50 | 2/2 / 2/2 |
| Maiduguri | **6.8** / 8.5 | **1.84** / 2.31 | 2/2 / 2/2 |
| Mubi | 15.7 / **15.2** | 4.81 / **4.64** | 1/1 / 1/1 |
| Potiskum | 30.5 / **29.9** | 8.46 / **8.29** | 1/2 / 1/2 |
| **All 9** | **14.8** / 15.6 | **4.12** / 4.33 | 14/16 / 13/16 |

**3 months, backtest**

| Market | MAE NGN/kg Today / v8 | MAPE % Today / v8 | Direction Today / v8 |
|---|---|---|---|
| Biu | **38.7** / 39.0 | **12.68** / 12.78 | 0/2 / 0/2 |
| Damaturu | 28.8 / **27.5** | 8.56 / **8.20** | 0/2 / 0/2 |
| Dandume | **49.3** / 53.5 | **14.57** / 15.81 | 0/2 / 0/2 |
| Ibadan, Bodija | **62.7** / 63.5 | **13.78** / 13.96 | 0/1 / 0/1 |
| Kano, Dawanau | **39.0** / 47.9 | **9.14** / 11.33 | 1/2 / 1/2 |
| Kaura Namoda | 52.1 / **50.7** | 13.98 / **13.58** | 1/2 / 1/2 |
| Maiduguri | 28.6 / **27.9** | 7.76 / **7.56** | 1/2 / 1/2 |
| Mubi | **11.2** / 16.7 | **3.42** / 5.11 | 2/2 / 2/2 |
| Potiskum | **27.0** / 30.4 | **7.53** / 8.54 | 1/2 / 1/2 |
| **All 9** | **37.5** / 39.7 | **10.16** / 10.76 | 6/17 / 6/17 |

**6 months, backtest**

| Market | MAE NGN/kg Today / v8 | MAPE % Today / v8 | Direction Today / v8 |
|---|---|---|---|
| Biu | **42.1** / 51.9 | **13.80** / 17.00 | 2/2 / 2/2 |
| Damaturu | **32.8** / 38.5 | **9.73** / 11.39 | 2/2 / 2/2 |
| Dandume | 49.8 / **45.1** | 14.79 / **13.35** | 1/2 / 1/2 |
| Ibadan, Bodija | **94.6** / 104.8 | **20.80** / 23.07 | 1/2 / 1/2 |
| Kano, Dawanau | 44.0 / **41.3** | 10.78 / **9.75** | 0/2 / 1/2 |
| Kaura Namoda | **74.5** / 81.6 | **20.14** / 22.12 | 1/2 / 1/2 |
| Maiduguri | **74.1** / 79.3 | **20.48** / 21.95 | 1/2 / 1/2 |
| Mubi | **10.1** / 17.9 | **3.08** / 5.48 | 2/2 / 2/2 |
| Potiskum | **45.5** / 55.1 | **12.77** / 15.38 | 1/2 / 1/2 |
| **All 9** | **51.9** / 57.3 | **14.04** / 15.50 | 11/18 / 12/18 |

