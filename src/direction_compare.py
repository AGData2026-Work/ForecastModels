"""
Direction right (and MAE / MAPE) for today's production and v8 under three weightings: the owner's earlier
0.75/0.50/0.25, the 20 Nov production weights 0.75/0.60/0.60, and 50/50 (2026-11-20). Same pairs as
src/compare_today_v8.py; Sep-Oct 2026 also as counts out of 9 markets per target month, and 1 month as published
(today) / real-time replay (v8, src/realtime_replay.py).

    python src/direction_compare.py --out outputs/direction_compare
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from compare_today_v8 import backtest, blend, sep_oct_gru  # noqa: E402

SCHEMES = {"earlier owner 0.75/0.5/0.25": {1: 0.75, 3: 0.5, 6: 0.25}, "new 0.75/0.6/0.6": {1: 0.75, 3: 0.6, 6: 0.6},
           "50/50": {1: 0.5, 3: 0.5, 6: 0.5}}
AN = {"today": "outputs/compare_today_v8/analyst_forecasts_v6_today.csv", "v8": "outputs/joint_forecast/analyst_forecasts.csv"}


def sc(f, y, p0):
    e = (f - y).abs()
    ok = np.sign(f - p0) == np.sign(y - p0)
    return dict(n=len(y), right=int(ok.sum()), direction_pct=100 * ok.mean(), MAE=e.mean(), MAPE=100 * (e / y).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    an = {k: pd.read_csv(v, parse_dates=["origin", "target"]) for k, v in AN.items()}
    p = pd.read_parquet("data/panel_monthly_gapfilled_pit.parquet"); p["date"] = pd.to_datetime(p.date)
    obs = p[p.price_flag == "observed"].set_index(["market", "date"]).price
    rp = pd.read_csv("outputs/realtime_replay/pairs.csv", parse_dates=["origin", "target"])
    rows = []
    for h in (1, 3, 6):
        bt = {k: backtest(an[k], k, h) for k in an}
        keys = bt["today"][["market", "origin"]].merge(bt["v8"][["market", "origin"]])
        so = sep_oct_gru(h, Path("outputs/oct2026_extend"), obs)
        for k in an:
            x = bt[k].merge(keys)
            y = so.merge(an[k][an[k].h == h][["market", "origin", "p0", "recommended"]], on=["market", "origin"])
            y["GRU"] = y[f"GRU_{k}"]
            for s, W in SCHEMES.items():
                sysname = f"{'Today' if k == 'today' else 'v8'}, {s}"
                fx = blend(x.GRU, x.p0g, x.recommended, x.p0, W[h])
                for per, lo, hi in [("All years", "2000-01-01", "2026-09-01"), ("Oct 2024 to Sep 2026", "2024-10-01", "2026-09-01")]:
                    m = (x.target >= lo) & (x.target <= hi)
                    rows.append(dict(set=per, h=h, system=sysname, **sc(fx[m], x.actual[m], x.p0g[m])))
                fy = blend(y.GRU, y.p0g, y.recommended, y.p0, W[h])
                for per, m in [("Sep 2026", y.target == "2026-09-01"), ("Oct 2026", y.target == "2026-10-01"), ("Sep-Oct 2026", y.target.notna())]:
                    rows.append(dict(set=f"{per} (backtest)", h=h, system=sysname, **sc(fy[m], y.actual[m], y.p0g[m])))
                if h == 1:
                    acol = "inflation_adjusted" if k == "today" else "v8_replay"
                    f = blend(rp.gru, rp.origin_price_gru, rp[acol], rp.origin_price_analyst, W[1])
                    for per, m in [("Sep 2026", rp.target == "2026-09-01"), ("Oct 2026", rp.target == "2026-10-01"), ("Sep-Oct 2026", rp.target.notna())]:
                        rows.append(dict(set=f"{per} (published / replay)", h=1, system=sysname, **sc(f[m], rp.actual[m], rp.origin_price_gru[m])))
    t = pd.DataFrame(rows)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    t.round(3).to_csv(Path(a.out) / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    for s in t.set.unique():
        print("==", s)
        z = t[t.set == s]
        v = z.pivot_table(index="system", columns="h", values="direction_pct", sort=False).round(1)
        r = z.pivot_table(index="system", columns="h", values="right", sort=False).astype(int).astype(str) + "/" + z.pivot_table(index="system", columns="h", values="n", sort=False).astype(int).astype(str)
        print(pd.concat([v, r], axis=1, keys=["dir %", "right"]).to_string())


if __name__ == "__main__":
    main()
