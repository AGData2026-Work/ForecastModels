"""
Two-month price patterns before any model (owner request, 2026-11-09; workplan phase 1).

    .venv/bin/python src/patterns_2month.py --out outputs/h2_20261109/patterns

From the production panel's FEWS NET observed prices only (no fills), 15 scored markets (Aba excluded, as in the grid):
  by_start_month.csv  2-month log change by calendar start month (Jan -> Mar ... Dec -> Feb), pooled over markets and
                      years: n, median %, share falling, 10th / 90th percentiles; also the 1- and 3-month medians
  jul_sep.csv         Jul -> Sep by year: median % over markets, markets rising / falling
  naive.csv           do-nothing error at 1 / 2 / 3 / 6 months on the backtest grid (data/monthly_grid_gapfilled_pit_h2_20261109),
                      MAPE and MAE by period, so the 2-month error can be placed between 1 and 3
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PANEL = "data/panel_monthly_gapfilled_pit.parquet"
GRID = "data/monthly_grid_gapfilled_pit_h2_20261109.parquet"
PERIODS = [("All years", "2015-01-01", "2100-01-01"), ("2019-24", "2019-01-01", "2024-12-31"),
           ("Oct 2024-Sep 2026", "2024-10-01", "2100-01-01")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/h2_20261109/patterns")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = pd.read_parquet(PANEL)
    p["date"] = pd.to_datetime(p.date)
    p = p[(p.market != "Aba") & (p.price_flag == "observed")]
    w = np.log(p.pivot(index="date", columns="market", values="price"))
    w = w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="MS"))
    ch = {h: (w.shift(-h) - w).stack().rename("r").reset_index().rename(columns={"level_0": "date"}) for h in (1, 2, 3)}
    rows = []
    for m in range(1, 13):
        r = ch[2][ch[2].date.dt.month == m].r
        rows.append({"start_month": pd.Timestamp(2001, m, 1).strftime("%b"),
                     "window": f"{pd.Timestamp(2001, m, 1):%b} -> {pd.Timestamp(2001, m, 1) + pd.DateOffset(months=2):%b}",
                     "n": len(r), "median_2m_pct": 100 * np.expm1(r.median()), "share_falling_pct": 100 * (r < 0).mean(),
                     "p10_pct": 100 * np.expm1(r.quantile(.1)), "p90_pct": 100 * np.expm1(r.quantile(.9)),
                     "median_1m_pct": 100 * np.expm1(ch[1][ch[1].date.dt.month == m].r.median()),
                     "median_3m_pct": 100 * np.expm1(ch[3][ch[3].date.dt.month == m].r.median())})
    B = pd.DataFrame(rows)
    B.round(1).to_csv(out / "by_start_month.csv", index=False)
    j = ch[2][ch[2].date.dt.month == 7]
    J = j.groupby(j.date.dt.year).r.agg(n="size", median_pct=lambda r: 100 * np.expm1(r.median()),
                                        rising=lambda r: int((r > 0).sum()), falling=lambda r: int((r < 0).sum()))
    J.round(1).to_csv(out / "jul_sep.csv")
    g = pd.read_parquet(GRID)
    g["target"] = pd.to_datetime(g.target)
    N = []
    for h in (1, 2, 3, 6):
        for per, s0, s1 in PERIODS:
            q = g[(g.horizon == h) & (g.target >= s0) & (g.target <= s1)]
            N.append({"h": h, "period": per, "n": len(q), "naive_MAE": (q.naive - q.actual).abs().mean(),
                      "naive_MAPE": 100 * ((q.naive - q.actual).abs() / q.actual).mean()})
    N = pd.DataFrame(N)
    N.round(1).to_csv(out / "naive.csv", index=False)
    pd.set_option("display.width", 200)
    print(B.round(1).to_string(index=False)); print(J.round(1).to_string()); print(N.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
