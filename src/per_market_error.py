"""
MAE / MAPE per market, today's production vs v8, analyst weights 0.75 / 0.50 / 0.25, official FEWS NET prices only
(origin and target both observed), same pairs as src/direction_cushion.py (2026-11-20).

    python src/per_market_error.py --out outputs/per_market_error
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from compare_today_v8 import backtest, blend  # noqa: E402
from direction_cushion import AN, W  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    an = {k: pd.read_csv(v, parse_dates=["origin", "target"]) for k, v in AN.items()}
    p = pd.read_parquet("data/panel_monthly_gapfilled_pit.parquet"); p["date"] = pd.to_datetime(p.date)
    isobs = set(p[p.price_flag == "observed"].set_index(["market", "date"]).index)
    rows = []
    for h in (1, 3, 6):
        bt = {k: backtest(an[k], "today" if k == "Today" else "v8", h) for k in an}
        keys = bt["Today"][["market", "origin"]].merge(bt["v8"][["market", "origin"]])
        for k in an:
            x = bt[k].merge(keys)
            x = x[[(m, o) in isobs and (m, t) in isobs for m, o, t in zip(x.market, x.origin, x.target)]]
            x = x.assign(f=blend(x.GRU, x.p0g, x.recommended, x.p0, W[h]))
            x["e"] = (x.f - x.actual).abs(); x["ape"] = 100 * x.e / x.actual; x["ne"] = (x.p0g - x.actual).abs()
            for per, lo, hi in [("All years", "2000-01-01", "2026-09-01"), ("Oct 2024 to Sep 2026", "2024-10-01", "2026-09-01")]:
                s = x[(x.target >= lo) & (x.target <= hi)]
                g = s.groupby("market").agg(n=("e", "size"), MAE=("e", "mean"), MAPE=("ape", "mean"), naive_MAE=("ne", "mean"))
                rows.append(g.reset_index().assign(set=per, h=h, system=k))
    t = pd.concat(rows)
    w = t.pivot_table(index=["set", "h", "market"], columns="system", values=["n", "MAE", "MAPE", "naive_MAE"])
    w.columns = [f"{v}_{s}" for v, s in w.columns]
    w = w.reset_index()[["set", "h", "market", "n_Today", "MAE_Today", "MAE_v8", "MAPE_Today", "MAPE_v8", "naive_MAE_v8"]]
    w = w.rename(columns={"n_Today": "n", "naive_MAE_v8": "naive_MAE"})
    w["v8_better_MAPE"] = w.MAPE_v8 < w.MAPE_Today
    Path(a.out).mkdir(parents=True, exist_ok=True)
    w.round(2).to_csv(Path(a.out) / "per_market.csv", index=False)
    pd.set_option("display.width", 250)
    print(w.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
