"""
Data for the shareable driver view of the joint forecast (owner request, 2026-11-23: joint view only, a short blurb per
driver, the last 12 months of each driver at a sample market).

    .venv/bin/python src/driver_view_data.py --dir outputs/driver_view_20261123

Reads pushes_long.csv from src/driver_weights.py (run with --gru outputs/gru_attribution_20261123/pushes_by_forecast.csv,
the GRU attribution rerun on panel v15 so it reaches October 2026). Joint rows only. Drivers folded to nine as in
src/driver_weights_export.py. Writes view_data.json, embedded by src/driver_view_page.py.
  share_all   share of the joint forecast's moves per driver, all origins (Jan 2017 to Oct 2026), by horizon
  share_12m   the same over the last 12 origins
  by_year     the same by origin year
  push        per market (and the average of the markets) x last 12 origins: each driver's push, % (100 x log change)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FOLD = {"Diesel": "Other", "Inflation": "Other", "Substitute crops": "Other"}
ORDER = ["Time of year", "Recent price path", "Weekly in-month signals", "Year-earlier prices", "Exchange rate",
         "Import cost gap", "Producing-area prices", "Rainfall and crop greenness", "Other"]


def shares(x: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    # mean |push| per theme, folded by summing, as a share of the total (as in driver_weights_export.py)
    t = x.assign(a=x.push.abs()).groupby(by + ["theme"]).a.mean().reset_index()
    t["driver"] = t.theme.replace(FOLD)
    t = t.groupby(by + ["driver"]).a.sum().unstack("driver").reindex(columns=ORDER).fillna(0.0)
    return 100 * t.div(t.sum(axis=1), axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/driver_view_20261123")
    a = ap.parse_args()
    d = Path(a.dir)
    P = pd.read_csv(d / "pushes_long.csv")
    P = P[(P.half == "Joint") & (P.theme != "Baseline drift")].copy()
    months = sorted(P.origin.unique())[-12:]
    L = P[P.origin.isin(months)]
    sa, s12, sy = shares(P, ["h"]), shares(L, ["h"]), shares(P, ["h", "year"])
    L = L.assign(driver=L.theme.replace(FOLD)).groupby(["h", "market", "origin", "driver"]).push.sum().reset_index()
    full = L.groupby("market").origin.nunique()
    markets = sorted(full[full == 12].index)
    push = {}
    for h in (1, 3, 6):
        q = L[(L.h == h) & L.market.isin(markets)]
        pv = q.pivot_table(index=["market", "driver"], columns="origin", values="push").reindex(columns=months)
        push[str(h)] = {m: [[round(100 * v, 3) for v in pv.loc[(m, dr)].tolist()] for dr in ORDER] for m in markets}
        avg = q.groupby(["driver", "origin"]).push.mean().unstack().reindex(index=ORDER, columns=months)
        push[str(h)]["__avg__"] = [[round(100 * v, 3) for v in r] for r in avg.values.tolist()]
    n = P.drop_duplicates(["market", "origin", "h"]).groupby("h").size()
    out = {"drivers": ORDER, "months": months, "markets": markets,
           "share_all": {str(h): sa.loc[h].round(1).tolist() for h in (1, 3, 6)},
           "share_12m": {str(h): s12.loc[h].round(1).tolist() for h in (1, 3, 6)},
           "by_year": {str(h): {"years": [int(y) for y in sy.loc[h].index],
                                "share": sy.loc[h].T.round(1).values.tolist()} for h in (1, 3, 6)},
           "push": push, "n_forecasts": {str(h): int(n[h]) for h in (1, 3, 6)},
           "period": [P.origin.min()[:7], P.origin.max()[:7]]}
    json.dump(out, open(d / "view_data.json", "w"), separators=(",", ":"))
    print(json.dumps({k: out[k] for k in ("months", "markets", "share_12m", "n_forecasts", "period")}, indent=0))
    for h in (1, 3, 6):
        print(h, "max |push| by driver, Kano:", np.abs(np.array(push[str(h)]["Kano, Dawanau"])).max(axis=1).round(2).tolist())


if __name__ == "__main__":
    main()
