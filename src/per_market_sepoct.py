"""
Per market MAE / MAPE / direction for targets Sep and Oct 2026, today's production vs v8, analyst weights
0.75 / 0.50 / 0.25, official FEWS NET prices only, with the standard 0.1% cushion (2026-11-20).

    python src/per_market_sepoct.py --out outputs/per_market_sepoct [--cushion 0.1]

Cushion (src/direction_cushion.py): an error within +/- cushion% of the actual counts as 0 and larger errors lose that
band; an actual move within +/- cushion% is flat and is left out of direction (also reported: flat counted as right).
1 month: as published (today) and real-time replay (v8, src/realtime_replay.py); 3 and 6 months: backtest (no
published forecasts exist for those origins). 1 month backtest also written for reference.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from compare_today_v8 import blend, sep_oct_gru  # noqa: E402
from direction_cushion import AN, OCT_PANEL, W  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cushion", type=float, default=0.1)
    a = ap.parse_args()
    c = a.cushion / 100
    an = {k: pd.read_csv(v, parse_dates=["origin", "target"]) for k, v in AN.items()}
    rd = lambda f: pd.read_parquet(f).assign(date=lambda x: pd.to_datetime(x.date))
    p, po = rd("data/panel_monthly_gapfilled_pit.parquet"), rd(OCT_PANEL)
    obs = p[p.price_flag == "observed"].set_index(["market", "date"]).price
    isobs, isobs_oct = set(obs.index), set(po[po.price_flag == "observed"].set_index(["market", "date"]).index)
    parts = []
    for h in (1, 3, 6):
        so = sep_oct_gru(h, Path("outputs/oct2026_extend"), obs)
        for k in an:
            y = so.merge(an[k][an[k].h == h][["market", "origin", "p0", "recommended"]], on=["market", "origin"])
            g = y[f"GRU_{'today' if k == 'Today' else 'v8'}"]
            y = y.assign(f=blend(g, y.p0g, y.recommended, y.p0, W[h]), system=k, source="backtest")
            parts.append(y[["market", "origin", "target", "h", "system", "source", "p0g", "f", "actual"]])
    rp = pd.read_csv("outputs/realtime_replay/pairs.csv", parse_dates=["origin", "target"])
    for k, col in [("Today", "inflation_adjusted"), ("v8", "v8_replay")]:
        f = blend(rp.gru, rp.origin_price_gru, rp[col], rp.origin_price_analyst, W[1])
        parts.append(pd.DataFrame(dict(market=rp.market, origin=rp.origin, target=rp.target, h=1, system=k,
                                       source="published / replay", p0g=rp.origin_price_gru, f=f, actual=rp.actual)))
    d = pd.concat(parts, ignore_index=True)
    vint = lambda r: isobs_oct if (r.source != "backtest" and r.origin == pd.Timestamp("2026-08-01")) else isobs
    d = d[[(r.market, r.origin) in vint(r) and (r.market, r.target) in isobs for r in d.itertuples()]].copy()
    d["e"] = (d.f - d.actual).abs()
    d["e_c"] = (d.e - c * d.actual).clip(lower=0)
    d["ape_c"] = 100 * d.e_c / d.actual
    fm, am = d.f / d.p0g - 1, d.actual / d.p0g - 1
    d["flat"] = am.abs() < c
    d["right"] = (np.sign(fm) == np.sign(am)) & ~d.flat
    g = d.groupby(["source", "h", "market", "system"]).agg(n=("e", "size"), MAE=("e_c", "mean"), MAPE=("ape_c", "mean"),
                                                        flat=("flat", "sum"), right=("right", "sum")).reset_index()
    g["scored"] = g.n - g.flat
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d.round(3).to_csv(out / "pairs.csv", index=False)
    g.round(3).to_csv(out / f"per_market_cushion{a.cushion:g}.csv", index=False)
    pd.set_option("display.width", 250)
    print(g.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
