"""
Weekly GRU test panel and grid with FEWS NET's real weekly quotes for Oct 2024 to Oct 2026 (owner request, 2026-11-18:
"weekly GRU rerun with the new updated data").

    .venv/bin/python src/build_oos_realweekly.py

Why: the D-70 to D-73 tests (src/build_oos_2024_26.py) had only FEWS NET's monthly values after Sep 2024 and held each
flat from its release. The owner's full pull of 11 Nov 2026 has the weekly quotes themselves (one a month Apr-Sep 2025,
none in some months, 4-5 a month from Dec 2025), so the test can now use real weekly prices as inputs and targets.

Panel (data/panel_weekly_oos2026_realweekly.parquet), from data/panel_weekly_oos2026_fewsdiesel_v20261106.parquet:
- price from 2024-09-25 on = the FEWS NET weekly quote of that week (white wholesale, NGN/kg), NaN where none; the
  config's 13-week interpolation then fills short gaps between published quotes.
- target_price = the same quote; target_known_date = the 15th of the next month (when the month is taken to be public,
  as in D-71), so a retrain at a cut uses only targets published by then; target_from_price = 0 from 2024-09-25.
- upstream_price recomputed the same way (the upstream market's quote, lagged by the panel's upstream_lag_weeks).
- 4 weeks added (2026-10-07 to 2026-10-28) so October targets exist; drivers carried forward from 2026-09-30 (only
  the targets use these rows; flagged oos_price_source = 'real_weekly_driver_carried').
Grid (data/oos_grid_realweekly.parquet): for each market and month from Sep 2024 to Sep 2026, the origin is the last
week of that month with a FEWS NET quote (the latest published week when the month is released); target = origin + 4,
13, 26 weeks; actual = the FEWS NET quote of the target week, only where one exists; naive = the origin quote.
FEWS NET dates its 2025 quotes at month end; each is moved to the panel Wednesday on or before its date (logged).
Leakage: an origin is an observed week, so the input window holds only quotes at or before it (interpolation fills gaps
between published quotes, never past the origin). The forecast is issued when the month is public (about the 15th of the
next month), as in the monthly production design.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

BASE = "data/panel_weekly_oos2026_fewsdiesel_v20261106.parquet"
WEEKLY = "data/external/fewsnet_full_20261111/20261111_FEWSNET_API_Nigeria_Maize_Weekly_Long_v1.csv"
START = pd.Timestamp("2024-09-25")
END = pd.Timestamp("2026-10-28")
SCORED = ["Aba", "Biu", "Damaturu", "Dandume", "Giwa", "Gombe", "Gujungu", "Gwandu, Dodoru", "Ibadan, Bodija",
          "Kano, Dawanau", "Kaura Namoda", "Lagos, Mile 12", "Maiduguri", "Mubi", "Potiskum", "Saminaka"]


def main() -> None:
    p = pd.read_parquet(BASE)
    w = pd.read_csv(WEEKLY, parse_dates=["period_date"])
    w = w[w.series == "white_wholesale"].copy()
    # FEWS NET dates its 2025 quotes at month end (e.g. 2025-05-31) rather than on the Wednesday weeks the panel uses:
    # each quote goes to the panel Wednesday on or before its date (if two land on one week, the later is kept)
    snapped = w.period_date - pd.to_timedelta((w.period_date.dt.weekday - 2) % 7, unit="D")
    n_snapped = int((snapped != w.period_date).sum())
    w["period_date"] = snapped
    w = w.sort_values("period_date").drop_duplicates(["market", "period_date"], keep="last")
    w = w.set_index(["market", "period_date"]).ngn_per_kg
    log = {"base_panel": BASE, "weekly": WEEKLY, "quotes_moved_to_their_wednesday": n_snapped}
    # extend to END, drivers carried forward
    last = p[p.date == p.date.max()].copy()
    ext = []
    for k, d in enumerate(pd.date_range(p.date.max() + pd.Timedelta(weeks=1), END, freq="7D"), start=1):
        e = last.copy()
        e["date"], e["time_idx"] = d, last.time_idx + k
        for i in (1, 2, 3, 4):
            e[f"sin{i}"] = np.sin(2 * np.pi * i * e.time_idx / 52.18)
            e[f"cos{i}"] = np.cos(2 * np.pi * i * e.time_idx / 52.18)
        e["oos_price_source"] = "real_weekly_driver_carried"
        ext.append(e)
    p = pd.concat([p] + ext, ignore_index=True).sort_values(["market", "date"]).reset_index(drop=True)
    log["weeks_added"] = len(ext)
    new = p.date >= START
    q = np.array([w.get((m, d), np.nan) for m, d in zip(p.market, p.date)])
    p.loc[new, "price"] = q[new]
    p.loc[new, "target_price"] = q[new]
    p.loc[new, "target_from_price"] = 0.0
    p.loc[new, "target_known_date"] = [(d + pd.offsets.MonthBegin(1)).replace(day=15) for d in p.loc[new, "date"]]
    p.loc[new & (p.oos_price_source != "real_weekly_driver_carried"), "oos_price_source"] = "fews_weekly_real"
    p.loc[new, "is_proxy_price"] = False
    # upstream: the upstream market's quote, lagged
    up = []
    for m, d, um, lag, cur in zip(p.market, p.date, p.upstream_market, p.upstream_lag_weeks, p.upstream_price):
        if d < START or not isinstance(um, str):
            up.append(cur)
        else:
            up.append(w.get((um, d - pd.Timedelta(weeks=int(lag) if pd.notna(lag) else 0)), np.nan))
    p["upstream_price"] = up
    log["new_rows"] = int(new.sum())
    log["new_rows_with_quote"] = int(np.isfinite(q[new]).sum())
    p.to_parquet("data/panel_weekly_oos2026_realweekly.parquet", index=False)
    # grid
    G = []
    pv = p.pivot(index="date", columns="market", values="price")
    for m in SCORED:
        s = w.get(m)
        if s is None:
            continue
        s = s[(s.index >= START) & (s.index <= pd.Timestamp("2026-09-30"))]
        for mo, g in s.groupby(s.index.to_period("M")):
            o = g.index.max()
            for h in (4, 13, 26):
                t = o + pd.Timedelta(weeks=h)
                G.append({"market": m, "horizon": h, "origin": o, "target": t, "actual": w.get((m, t), np.nan),
                          "naive": float(g.loc[o]), "panel_fe": np.nan, "origin_month": str(mo)})
    G = pd.DataFrame(G)
    G.to_parquet("data/oos_grid_realweekly.parquet", index=False)
    log["grid_rows"] = len(G)
    log["grid_rows_with_actual"] = {int(h): int(g.actual.notna().sum()) for h, g in G.groupby("horizon")}
    log["origins"] = int(G.origin.nunique())
    json.dump(log, open("data/oos_realweekly.log.json", "w"), indent=1, default=str)
    print(json.dumps(log, indent=1, default=str))


if __name__ == "__main__":
    main()
