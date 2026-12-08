# What the analyst's Inflation Adjusted model depends on

The joint forecast's second component. Everything below is in this pack; checked 2026-10-30, updated 2026-11-06 (pack v5: inputs through Oct 2026, October as stand-ins; confirmed by the owner). **No Excel workbook is
needed.** His model reads the CSV files in `data/analyst_inputs/`; a script adds each new month from the sources.

## His code (exactly as received)

| File | What it is | Received | SHA-256 (first 16) |
|---|---|---|---|
| `vendor/analyst_v4/v2_models.py` | His model: every signal, the monthly re-learned weights, all five of his models | 2026-10-26 | `0d76bfc7dd0ae2d6` |
| `vendor/analyst_v4/refit_feature_model_v4.py` | His script that reads his workbook and runs `v2_models.py`. Not used in the run; kept so the CSV export can be repeated if he sends a new workbook | 2026-10-26 | `c555713bc3f96d8c` |

`v2_models.py` reads one bundle of tables (`D_OVERRIDE`). `src/analyst_inputs.py` builds that bundle from the CSVs
(`load_inputs`) and runs his code on it (`run_model`); `src/analyst_forecast.py --inputs data/analyst_inputs` writes
`outputs/joint_forecast/analyst_forecasts.csv`. One change from his own run: headline inflation is lagged one month
("as published", since the NBS publishes it around the 15th-16th); `--as-in-workbook` removes the lag. Python packages
his code needs: pandas, numpy, scikit-learn, openpyxl (in `requirements.txt`).

**How we know the CSVs are a faithful replacement.** The CSVs were written from his workbook of 21 Oct 2026
(`src/analyst_inputs.py export`). On the build machine, his model run on the CSVs gives the same forecasts as run on
his workbook, with relative difference 0.0, both as published and as in his workbook (`src/analyst_inputs.py check`),
and reproduces the production `analyst_forecasts.csv` exactly (verify stage 5). The look-ahead truncation test passes
on the CSVs (stage 8).

## The input files (`data/analyst_inputs/`)

Months are month-start dates (`YYYY-MM-01`), Jan 2015 to Oct 2026 (142 months). Market names are column headers;
four contain commas and are quoted (`"Kano, Dawanau"`, `"Gwandu, Dodoru"`, `"Lagos, Mile 12"`, `"Ibadan, Bodija"`), so
read them with a CSV parser, never by splitting on commas.

| File | Rows | Contents | Used for | Source and update rule (`src/analyst_inputs_update.py`) | Jan-Aug 2026 rebuilt from source vs shipped |
|---|---|---|---|---|---|
| `white_price_ngn_per_kg.csv` | 142 x 15 markets | White maize wholesale, NGN/kg | Every model; the starting price | Data team's consolidated price file, sheet `Data`, rows with `period_type` = month, column `value` (to Jun 2026; from Jul 2026 the production panel in the same layout, owner decision of 6 Nov, see below) | 88 of 88 cells equal (2,006 of 2,006 over all years) |
| `white_observed.csv` | 142 x 15 | 1 = observed by FEWS NET, 0 = filled, blank = no price | Scoring only | Same rows, `1 - is_estimate` | 88 of 88 |
| `yellow_price_ngn_per_kg.csv` | 142 x 11 | Yellow maize wholesale, NGN/kg | Training only (26 series) and national averages | FEWS NET monthly pull (`sources/20261012_FEWSNET_API_Nigeria_MarketPrices_2003-10_2026-08_v2.xlsx`, sheet `all_rows_as_pulled`), product Maize Grain (Yellow), Wholesale, value / kg in the unit | 36 of 40 (1,306 of 1,349 all years; his history sometimes used the mean of weekly quotes instead) |
| `sorghum_price_ngn_per_100kg.csv` | 142 x 15 | White sorghum wholesale, **NGN per 100 kg** (his unit; the signal is a ratio to its own 12-month mean, so the unit cancels) | Maize vs sorghum signal | Same FEWS NET pull, Sorghum (White), Wholesale, per 100 kg | 55 of 64 (1,681 of 1,703 all years) |
| `weekly_quotes.csv` | 13,681 | `type` (White / Yellow), `market`, `week_end`, `price_ngn_per_kg`, `source` | Weekly trend and month-end signals (his main 1-month driver); producing-area momentum | FEWS NET weekly API (`src/fetch_fewsnet_weekly.py`, white and `--product yellow`; `sources/analyst_inputs/20261021_..._WeeklyMaizeWhite_v1.csv`, `20261030_..._WeeklyMaizeYellow_v1.csv`); plus `kasuwa_weekly.csv` rows for a market-month with no FEWS NET white quote | 471 of 471 FEWS NET quotes |
| `macro_monthly.csv` | 142 | `headline_mom`, `food_mom`, `cpi`, `fx_parallel`, `fx_official`, `world_maize`, `diesel`, `petrol`, `logistics`, `duty` | headline_mom: original model at 3 and 6 months; cpi: seasonal index; fx_parallel: exchange-rate signal and import cost; fx_official: premium; world_maize, logistics, duty: import cost and import window. food_mom, diesel, petrol: not used | `headline_mom`, `food_mom`, `cpi`, `fx_parallel` copied from `manual_monthly.csv`; `fx_official` = monthly mean of the CBN central rate (`data/external/20261002_CBN_API_..._v1.csv`); `world_maize`, `logistics`, `duty` = `fob_usd_t`, `freight_usd_t`, `duty` of the import parity CSV (`data/external/20261012_NADIH_ImportParity_..._v1.csv`, rebuilt by `src/build_import_parity.py` from the NADIH file in `sources/analyst_inputs/`); diesel, petrol left blank | 56 of 56 used cells (140 of 140 months for world maize, freight, duty all years) |
| `manual_monthly.csv` | 142 | `headline_mom`, `food_mom` (NBS CPI report, % month on month), `cpi` (his index, Jan 2015 = 100), `fx_parallel` (NGN per USD, street) | The only values a person enters | One row a month, typed in | n/a |
| `kasuwa_weekly.csv` | 115 | Kasuwa white maize quotes (Biliri, Giwa, Hadejia, Kumo, Pambegua markets) | Fills weekly quotes where FEWS NET has none | Appended by hand when new quotes arrive | n/a; without this file the Aug-2026 forecasts moved up to 4.6%, with it at most 0.2% |
| `zones.csv`, `zone_bands.csv` | 15, 5 | Zone of each market; allowed error band per zone | His "within band" score only; no forecast changes | Fixed | n/a |

"Rebuilt from source vs shipped" is verify stage 9a (`recreation/expected/analyst_inputs_update_check_2026-01_2026-08.csv`).
Stage 9b rewrites those eight months from the sources into a copy and reruns his model: forecasts before 2026 are
unchanged and 2026 forecasts move by at most 0.2% (medians about 0.01%), coming from the yellow and sorghum cells.

## The update of 6 Nov 2026 (Jul, Aug, Sep 2026), confirmed by the owner

| Item | Value | Source |
|---|---|---|
| White maize prices, Jul-Sep | from production panel v13 (FEWS NET's published values incl. its Jul/Aug revisions; Giwa and Saminaka filled) | `sources/analyst_inputs/20261106_AnalystWhitePrices_FromPanelV13_2026-07_2026-09_v1.xlsx`, in the consolidated file's layout. Owner decision: the data team's consolidated file (15 Oct) still held old September stand-ins and pre-revision July/August, so his prices now come from the production panel, the same starting prices as the GRU |
| Street naira, Sep | 1,395 NGN/USD | press BDC quotes (owner confirmed) |
| NBS inflation, Sep | headline +0.06%, food -1.55% month on month | NBS CPI report, Sep 2026 (owner confirmed) |
| CPI index, Sep | 610.770 = Aug 610.404 x 1.0006 | interim rule: extended by the headline rate |
| World maize, Aug and Sep | 221.30 and 236.92 USD/t (FRED, IMF) | replaces NADIH's provisional 224.0 and 208.7 (NADIH equals FRED in 247 of 249 months) |
| Weekly quotes, Sep | 40 white and 25 yellow (FEWS NET, pulled 6 Nov), 13 Kasuwa | `sources/analyst_inputs/` |
| Yellow maize, sorghum, Sep | 5 and 8 markets | FEWS NET monthly (published 4 Oct) |

October 2026 (pack v5, owner confirmed 6 Nov): white maize = panel v14 stand-ins for 8 markets (estimated, observed flag
0); street naira 1,377 (estimate from press BDC quotes); world maize and freight carried from September, official rate
= CBN October mean 1,338.49; NBS October inflation not yet published (blank; his as-published run uses September's);
weekly: no FEWS NET quotes, 3 Kasuwa quotes. Forecasts for every earlier origin unchanged by the October row.

Effect of Jul-Sep: forecasts for origins before Jun 2026 identical to pack v3; Jun-Aug 2026 origins move by up to 4.1%. Verify
stage 9 rebuilds Jul-Sep from these sources and reproduces the shipped inputs and forecasts exactly.

## Monthly routine (also `RECREATE.md` section 4, step 5)

```
python src/fetch_fewsnet_weekly.py --out data/external/<YYYYMMDD>_FEWSNET_API_Nigeria_WeeklyMaizeWhite_v1.csv
python src/fetch_fewsnet_weekly.py --product yellow --out data/external/<YYYYMMDD>_FEWSNET_API_Nigeria_WeeklyMaizeYellow_v1.csv
# add one row to data/analyst_inputs/manual_monthly.csv; add any new Kasuwa quotes to kasuwa_weekly.csv
python src/analyst_inputs_update.py --months <YYYY-MM> --check --consolidated <file> --weekly-white <file> \
    --weekly-yellow <file> --fewsnet-monthly <file> --cbn <file> --parity <file>        # look, writes nothing
python src/analyst_inputs_update.py --months <YYYY-MM> ...same arguments without --check  # writes the month
python src/analyst_forecast.py --inputs data/analyst_inputs --out outputs/joint_forecast/analyst_forecasts.csv
```

The updater replaces only the months named; a source that has nothing for the month leaves the cell blank and the
`--check` printout shows it, nothing is filled in. Include the previous month in `--months` when FEWS NET revises it.

## Still open

1. **Hand-entered values.** NBS headline and food inflation and the CPI, and the street naira rate, have no
   machine-readable source in this pack. The street rate has come from press BDC quotes since Jan 2025 (FEWS NET's
   `exchangeratevaluefacts` before that).
2. **The `cpi` column is his own index**, not a chain of `headline_mom` (the two agree in only 23 of 139 months, likely
   because of the 2024-25 NBS rebasing). How he extends it each month is not documented; until he confirms, extend it
   by the NBS all-items index's month-on-month ratio. It feeds only his seasonal index.
3. **Kasuwa quotes** have no feed; ask him for the route he uses.
4. **His history for yellow maize and sorghum** mixes FEWS NET's monthly figure with his own weekly means in a few
   cells (see the table). New months use FEWS NET's monthly figure; the old cells are kept as he had them.
5. **If he changes his model's inputs** (a new signal, a new tab), the CSV set and `load_inputs` must follow. Ask him
   to send changes as code or CSVs; a new workbook can still be converted with `src/analyst_inputs.py export`.
6. **Import intelligence version**: he cites the NADIH Volatility workbook v5; this pack ships v6. His freight, duty and
   world maize price equal the parity CSV in all 140 months, so the values agree.
