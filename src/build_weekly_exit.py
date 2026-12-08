"""
Weekly exit signal for the monthly GRU (owner request, 2026-11-13: does the weekly signal improve the model?).

    .venv/bin/python src/build_weekly_exit.py --kind last  --out data/external/20261113_Nowcast_FEWSNETWeeklyExit_Last_v1.csv
    .venv/bin/python src/build_weekly_exit.py --kind last2 --out data/external/20261113_Nowcast_FEWSNETWeeklyExit_Last2_v1.csv

FEWS NET's monthly value is the mean of the month's weekly quotes (checked: 2,332 of 2,332 months). The signal is how far
the end of the month sits from that mean: log(last weekly quote / monthly mean) (--kind last) or log(mean of the last two
weekly quotes / monthly mean) (--kind last2), per market and month, from the owner's full FEWS NET pull of 11 Nov 2026
(white wholesale). Only months with at least 3 weekly quotes get a value; others are left out, so the model sees the
feature with mask 0. The weekly quotes are published together with the monthly value, so the signal is known at the
forecast date (the 15th after FEWS NET's release) exactly when the monthly price is. Written in the layout
src/data.py attach_nowcast reads (market, origin_month, nowcast) for features.nowcast_path.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

WEEKLY = "data/external/fewsnet_full_20261111/20261111_FEWSNET_API_Nigeria_Maize_Weekly_Long_v1.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["last", "last2"], default="last")
    ap.add_argument("--min-weeks", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    w = pd.read_csv(WEEKLY, parse_dates=["period_date"])
    w = w[w.series == "white_wholesale"].sort_values("period_date")
    w["origin_month"] = w.period_date.dt.strftime("%Y-%m")
    g = w.groupby(["market", "origin_month"]).ngn_per_kg.agg(
        mean="mean", n="size", last="last", last2=lambda s: s.iloc[-2:].mean()).reset_index()
    g = g[g.n >= a.min_weeks]
    g["nowcast"] = np.log(g[a.kind] / g["mean"])
    g["source"] = f"FEWS NET weekly, log({a.kind} / monthly mean)"
    g[["market", "origin_month", "nowcast", "source", "n"]].rename(columns={"n": "n_weeks"}).to_csv(a.out, index=False)
    print(f"{len(g)} market-months, {g.market.nunique()} markets, {g.origin_month.min()} to {g.origin_month.max()}; "
          f"nowcast median {g.nowcast.median():.4f}, sd {g.nowcast.std():.4f}")


if __name__ == "__main__":
    main()
