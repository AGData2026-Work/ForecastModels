"""
Seasonal index of white maize wholesale prices, and how the last two years departed from it (owner request, 2026-11-11).

    .venv/bin/python src/seasonal_index.py --out outputs/seasonal_index_20261111

Data: data/panel_monthly_gapfilled_pit.parquet (the production panel), 15 scored markets (Aba excluded, as in the grid),
NGN/kg. This is analysis only; nothing here feeds a forecast (a seasonal index used by a model would have to be
point-in-time, D-59).

Index (ratio to moving average, in logs):
  1. Per market, a centred 2x12 moving average of log price. The average uses the panel price including its fills
     (interpolated, direct, stand-in) so that a single gap does not blank 13 months; it needs all 13 months present.
  2. Seasonal ratio = log price - moving average, kept only where the price is FEWS NET observed.
  3. Per calendar month, the mean ratio over markets and years; centred so the 12 months average 0; index = 100 x exp.
     Also the 25th / 75th percentiles and the share of years above the moving average.
  Two versions: all years, and "normal" = all years up to Oct 2024, used to judge the last two years so they are not
  measured against themselves.

Last two years (Nov 2024 to Oct 2026): each month's actual change on the previous month (median over markets with a
price in both months; the markets FEWS NET still reports, observed in Oct 2026, so the set does not change) against the normal change for that pair of calendar months (normal index ratio). Deviation = actual
- normal, percentage points. Rows say how many of the markets were FEWS NET observed in both months; fills (interpolated
months) make a change look smoother than it was. Seasonally adjusted level = price / normal index, median over markets,
Nov 2024 = 100. Season phases sum the monthly changes over harvest, post-harvest and lean months.

Writes seasonal_index.csv, seasonal_index_by_market.csv, last2y_monthly.csv, last2y_phases.csv, last2y_by_market.csv,
log.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PANEL = "data/panel_monthly_gapfilled_pit.parquet"
START, END = pd.Timestamp("2024-11-01"), pd.Timestamp("2026-10-01")
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def ratios(p: pd.DataFrame) -> pd.DataFrame:
    out = []
    for m, g in p.groupby("market"):
        g = g.set_index("date").reindex(pd.date_range(g.date.min(), g.date.max(), freq="MS"))
        lp = np.log(g.price)
        ma = lp.rolling(12, min_periods=12).mean().rolling(2, min_periods=2).mean().shift(-6)  # centred 2x12
        r = pd.DataFrame({"market": m, "date": g.index, "ratio": lp - ma, "flag": g.price_flag.values})
        out.append(r)
    r = pd.concat(out, ignore_index=True)
    return r[(r.flag == "observed") & r.ratio.notna()]


def index(r: pd.DataFrame) -> pd.DataFrame:
    s = r.groupby(r.date.dt.month).ratio.agg(n="size", mean="mean", p25=lambda x: x.quantile(.25),
                                               p75=lambda x: x.quantile(.75), above=lambda x: (x > 0).mean())
    c = s["mean"].mean()
    return pd.DataFrame({"month": MON, "n": s.n.values, "index": 100 * np.exp(s["mean"] - c).values,
                         "p25": 100 * np.exp(s.p25 - c).values, "p75": 100 * np.exp(s.p75 - c).values,
                         "share_above_trend_pct": 100 * s.above.values})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/seasonal_index_20261111")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    p = pd.read_parquet(PANEL)
    p["date"] = pd.to_datetime(p.date)
    p = p[p.market != "Aba"]

    r = ratios(p)
    all_years = index(r)
    normal = index(r[r.date < START])
    I = all_years.rename(columns=lambda c: c if c == "month" else f"all_{c}").merge(
        normal.rename(columns=lambda c: c if c == "month" else f"normal_{c}"), on="month")
    I["normal_mm_change_pct"] = 100 * (I.normal_index / I.normal_index.shift(1, fill_value=I.normal_index.iloc[-1]) - 1)
    I.round(2).to_csv(out / "seasonal_index.csv", index=False)
    bm = r[r.date < START].groupby(["market", r.date.dt.month]).ratio.mean().unstack()
    bm = (100 * np.exp(bm.sub(bm.mean(axis=1), axis=0))).set_axis(MON, axis=1)
    bm.insert(0, "years", r[r.date < START].groupby("market").date.apply(lambda d: d.dt.year.nunique()))
    bm.round(1).to_csv(out / "seasonal_index_by_market.csv")

    ni = dict(zip(range(1, 13), normal["index"]))
    q = p[(p.date >= START - pd.DateOffset(months=1)) & (p.date <= END) & p.price.notna()].sort_values(["market", "date"])
    q["prev"] = q.groupby("market").price.shift()
    q["prev_flag"] = q.groupby("market").price_flag.shift()
    q["prev_date"] = q.groupby("market").date.shift()
    q = q[(q.date >= START) & (q.prev_date == q.date - pd.DateOffset(months=1))]
    q["actual_pct"] = 100 * (q.price / q.prev - 1)
    q["normal_pct"] = [100 * (ni[d.month] / ni[(d - pd.DateOffset(months=1)).month] - 1) for d in q.date]
    q["deviation_pp"] = q.actual_pct - q.normal_pct
    q["both_observed"] = (q.price_flag == "observed") & (q.prev_flag == "observed")
    live = p[(p.date == END) & (p.price_flag == "observed")].market
    q = q[q.market.isin(live)]  # the markets FEWS NET still reports (observed at END): one fixed set for every month
    M = q.groupby("date").agg(markets=("market", "nunique"), both_observed=("both_observed", "sum"),
                              actual_pct=("actual_pct", "median"), normal_pct=("normal_pct", "first"),
                              deviation_pp=("deviation_pp", "median"),
                              markets_above_normal=("deviation_pp", lambda x: int((x > 0).sum()))).reset_index()
    sa = q.assign(sa=q.price / q.date.dt.month.map(ni) * 100)
    base = sa[sa.date == START].set_index("market").sa
    sa["sa_rel"] = 100 * sa.sa / sa.market.map(base)
    M = M.merge(sa.groupby("date").sa_rel.median().rename("seasonally_adjusted_level"), on="date")
    M.insert(1, "month", M.date.dt.strftime("%b %Y"))
    M.drop(columns="date").round(1).to_csv(out / "last2y_monthly.csv", index=False)

    phase = {11: "harvest (Oct-Dec)", 12: "harvest (Oct-Dec)", 10: "harvest (Oct-Dec)",
             1: "post-harvest (Jan-Apr)", 2: "post-harvest (Jan-Apr)", 3: "post-harvest (Jan-Apr)",
             4: "post-harvest (Jan-Apr)", 5: "lean (May-Aug)", 6: "lean (May-Aug)", 7: "lean (May-Aug)",
             8: "lean (May-Aug)", 9: "Sep"}
    M["season_year"] = np.where(M.date.dt.month >= 10, M.date.dt.year, M.date.dt.year - 1)
    M["season_year"] = M.season_year.astype(str) + "/" + (M.season_year + 1).astype(str).str[-2:]
    M["phase"] = M.date.dt.month.map(phase)
    lg = lambda s: 100 * np.expm1(np.log1p(s / 100).sum())
    P = M.groupby(["season_year", "phase"], sort=False).agg(
        months=("month", lambda m: f"{m.iloc[0]} to {m.iloc[-1]}"), actual_pct=("actual_pct", lg),
        normal_pct=("normal_pct", lg)).reset_index()
    P["deviation_pp"] = P.actual_pct - P.normal_pct
    P.round(1).to_csv(out / "last2y_phases.csv", index=False)

    q["season_year"] = np.where(q.date.dt.month >= 10, q.date.dt.year, q.date.dt.year - 1)
    B = q.groupby(["market", "season_year"]).agg(
        actual_pct=("actual_pct", lambda s: 100 * np.expm1(np.log1p(s / 100).sum())),
        normal_pct=("normal_pct", lambda s: 100 * np.expm1(np.log1p(s / 100).sum())),
        months=("date", "size")).reset_index()
    B["deviation_pp"] = B.actual_pct - B.normal_pct
    B.round(1).to_csv(out / "last2y_by_market.csv", index=False)

    log = {"panel": PANEL, "markets": sorted(p.market.unique().tolist()),
           "ratios_used_all": int(len(r)), "ratios_used_normal": int((r.date < START).sum()),
           "years_all": [int(r.date.dt.year.min()), int(r.date.dt.year.max())],
           "last2y_markets": sorted(q.market.unique().tolist()),
           "last2y_changes": int(len(q)), "last2y_changes_both_observed": int(q.both_observed.sum()),
           "note": "ratio needs a full centred 13-month window, so the latest ratio is 6 months before the panel end"}
    json.dump(log, open(out / "log.json", "w"), indent=1)
    pd.set_option("display.width", 220)
    print(I.round(1).to_string(index=False))
    print(M.drop(columns=["date"]).round(1).to_string(index=False))
    print(P.round(1).to_string(index=False))
    print(json.dumps(log))


if __name__ == "__main__":
    main()
