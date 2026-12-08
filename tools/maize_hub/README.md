# Maize forecast hub

One place for every maize forecast experiment, so two people can work at the same time and nothing drifts.

Each person runs `hub` on their own laptop. Everything it records lands in one **shared folder** (Google Drive,
OneDrive, Dropbox or a network share). Code versions live in the private GitHub repo, but you only ever press `hub sync`.

What it fixes:

| Drift we had | What the hub does |
|---|---|
| Code: the v8 pack arrived as a zip, separate from the repo | `hub sync` pulls the other person's code and pushes yours. Every run records the commit, plus any uncommitted changes as `code.patch` |
| Data: August prices were revised after 12 Oct and silently moved 5/9 to 7/9 | Data is frozen as named **vintages**. A vintage is never edited, and its checksum is checked before every score. A revision becomes a new vintage |
| Results: numbers from two machines were not comparable | Every run is scored by the same file (`hub/scoring.py`) to the house standard, and comparisons use identical pairs only |

## The scoring standard (owner, 20 Nov 2026)

* Official FEWS NET observed prices only, at the origin and the target. No interpolated, filled or stand-in prices.
* 0.1% cushion on every forecast: an error within 0.1% of the actual counts as 0 for MAE and MAPE.
* Direction first. A flat month (actual move within ±0.1%) counts as right.
* Two runs are compared only on identical (market, origin, horizon, kind) pairs, with a Diebold-Mariano p-value.

## Set up (once, about 5 minutes)

You need Python 3.9 or later, Git, and Google Drive for desktop. The model repo is
`github.com/AGData2026-Work/ForecastModels`.

The shared store is the Google Drive folder **Maize Forecast Hub** (owned by Bukunmi, shared with you as Editor). In
Drive on the web, right-click it under "Shared with me" and choose Organise > Add shortcut, into My Drive, so it appears
on your laptop under `~/Library/CloudStorage/GoogleDrive-<you>/My Drive/Maize Forecast Hub` (on Windows, `G:\My Drive\...`).
The hub code itself is in that folder too, under `app/maize_hub`.

```bash
pip install -e "<Drive>/My Drive/Maize Forecast Hub/app/maize_hub"
hub init --user <your name> --store "<Drive>/My Drive/Maize Forecast Hub" --project ~/code/ForecastModels
hub status
```

`--store` is the shared folder, the same one for both of you. `--project` is your own copy of the model repo.
Settings are saved in `~/.maizehub.json` on your machine only.

## Day to day

```bash
hub sync                                   # get the other person's latest code
hub branch weight-test                     # start your own branch: exp/<you>/weight-test
# ... change the model. The command below is an example: any script that writes the forecast file works ...
hub run "v8, weights 0.7/0.6/0.6" \
    --cmd "python src/joint_forecast.py backtest --weights 0.7,0.6,0.6 --out outputs/wt" \
    --forecasts outputs/wt/hub_forecasts.csv \
    --vintage fewsnet-panel-v15-202610 --model v8 --weights 0.7,0.6,0.6 \
    --note "testing a lower 1-month analyst weight"
hub sync -m "weight test 0.7/0.6/0.6"      # save and share your code
hub board --serve                          # open the leaderboard
```

`hub run` runs your command in the model repo (optional; leave `--cmd` out to record a file you already have). It then
records who, when, the code version, the data vintage, the model, the weights and your note, scores the file, and prints
the result against production.

## The forecast file every experiment writes

One CSV, one row per forecast:

| column | required | meaning |
|---|---|---|
| market | yes | market name as in the FEWS NET panel (`Ibadan, Bodija` keeps its comma; quote it) |
| origin | yes | the last price month the forecast knew, `YYYY-MM-01` |
| h | yes | horizon in months (1, 3, 6) |
| origin_price | yes | the price the forecast moves from (NGN/kg) |
| forecast | yes | the forecast price (NGN/kg) |
| kind | no | `backtest` (default) or `realtime`, meaning as published, or replayed with only what was known on the day |
| target | no | defaults to origin + h months |
| origin_observed | no | true/false. Use it when the origin price came from an earlier vintage, as in a real-time replay. Leave blank to use the vintage's flag |
| anything else | no | component columns (gru, analyst, ...) are kept with the run but not scored |

`examples/export_recreation_runs.py` shows how today's production and v8 were written in this format.

## Other commands

```bash
hub data add fewsnet-panel-v16-202611 data/panel_monthly_gapfilled_pit.parquet --note "November FEWS NET, published 10 Dec"
hub data list
hub runs                                   # every run; PROD marks production
hub show <run>                             # one run's full scorecard (a unique part of the name is enough)
hub compare <run A> <run B>                # A against B on identical pairs
hub promote <run> --note "why"             # make it production; history is kept
```

## How the shared folder stays safe with two writers

Nothing in the store is ever edited in place. Every vintage, run and promotion is a new folder or file, with a name
built from a timestamp and the user, so the sync client never has to merge two copies of one file. Production is
simply the latest file in `promotions/`. The only shared file that is rewritten is `board/index.html`, which anyone can
rebuild with `hub board`.

    <store>/vintages/<id>/      manifest.json (sha256 per file) + data, read-only
    <store>/runs/<run_id>/      run.json, forecasts.csv, pairs.csv, scorecard.csv, per_market.csv, code.patch, log.txt
    <store>/promotions/         one JSON per promotion
    <store>/board/index.html    the leaderboard

## Tests

```bash
python -m pytest tests
```
