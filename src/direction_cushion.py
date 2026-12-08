"""
Direction right with a +/- cushion, official FEWS NET prices only (2026-11-20; pack v8.1 standard 0.5%, D-83).

    python src/direction_cushion.py --out outputs/direction_cushion [--cushion 0.5]   (0.5% is the standard from 2026-11-30, D-83;
    0.1% was the standard from 2026-11-20)

Systems: today's production and v8, both with analyst weights 0.75 / 0.50 / 0.25. Pairs as src/compare_today_v8.py,
kept only where BOTH the origin price and the target price are FEWS NET observed (price_flag 'observed' in the
production panel; no interpolated, direct-fill or stand-in prices). Published / replay 1 month: origin price as
published, flag from the panel vintage of the day (12 Oct for Aug origin).

Actual move = actual / origin price - 1. Three scores:
  strict          sign of forecast move equals sign of actual move (no cushion; a flat actual counts as wrong)
  cushion, drop   actual moves within +/- cushion% are left out; direction scored on the rest
  cushion, free   actual moves within +/- cushion% count as right (the model is not penalised for them)
MAE / MAPE with cushion: an error within +/- cushion% of the actual price counts as 0; larger errors count in full
(owner rule 2026-11-27, D-83: "only zero errors inside the band"; before, larger errors also lost the band).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from compare_today_v8 import backtest, blend, sep_oct_gru  # noqa: E402

W = {1: 0.75, 3: 0.50, 6: 0.25}
AN = {"Today": "outputs/compare_today_v8/analyst_forecasts_v6_today.csv", "v8": "outputs/joint_forecast/analyst_forecasts.csv"}
OCT_PANEL = "/Users/augmentumadvisory/Desktop/NeuralNetworks/20260818_Maize_RNN_GRU_Challenger_Rebuild_v1/data/panel_monthly_gapfilled_pit_v3_20261012.parquet"


def score(f, y, p0, c):
    fm, am = f / p0 - 1, y / p0 - 1
    strict = np.sign(fm) == np.sign(am)
    small = am.abs() < c / 100
    big = ~small
    e = (f - y).abs()
    ec = e.where(e > c / 100 * y, 0.0)            # error inside +/- cushion% of the actual counts as 0; larger errors in full (D-83)
    return dict(n=len(y), MAE=e.mean(), MAPE=100 * (e / y).mean(), MAE_cushion=ec.mean(), MAPE_cushion=100 * (ec / y).mean(),
                n_err_in_cushion=int((e <= c / 100 * y).sum()), naive_MAE=(p0 - y).abs().mean(),
                naive_MAPE=100 * ((p0 - y).abs() / y).mean(), strict_right=int(strict.sum()), strict_pct=100 * strict.mean(),
                n_small=int(small.sum()), n_scored=int(big.sum()), drop_right=int(strict[big].sum()),
                drop_pct=100 * strict[big].mean() if big.any() else np.nan,
                free_right=int((strict | small).sum()), free_pct=100 * (strict | small).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cushion", type=float, default=0.5)   # 0.5% is the standard (owner, 2026-11-30, D-83)
    a = ap.parse_args()
    c = a.cushion
    an = {k: pd.read_csv(v, parse_dates=["origin", "target"]) for k, v in AN.items()}
    rd = lambda f: pd.read_parquet(f).assign(date=lambda x: pd.to_datetime(x.date))
    p, po = rd("data/panel_monthly_gapfilled_pit.parquet"), rd(OCT_PANEL)
    obs = p[p.price_flag == "observed"].set_index(["market", "date"]).price
    isobs = set(obs.index)
    isobs_oct = set(po[po.price_flag == "observed"].set_index(["market", "date"]).index)
    rows = []
    keep = lambda df, mk, o, t: np.array([(m, a_) in isobs and (m, b_) in isobs for m, a_, b_ in zip(df[mk], df[o], df[t])])
    for h in (1, 3, 6):
        k8 = {k: backtest(an[k], {"Today": "today", "v8": "v8"}[k], h) for k in an}
        keys = k8["Today"][["market", "origin"]].merge(k8["v8"][["market", "origin"]])
        so = sep_oct_gru(h, Path("outputs/oct2026_extend"), obs)
        for k in an:
            x = k8[k].merge(keys)
            x = x[keep(x, "market", "origin", "target")]
            fx = blend(x.GRU, x.p0g, x.recommended, x.p0, W[h])
            for per, lo, hi in [("All years", "2000-01-01", "2026-09-01"), ("Oct 2024 to Sep 2026", "2024-10-01", "2026-09-01")]:
                m = (x.target >= lo) & (x.target <= hi)
                rows.append(dict(set=per, h=h, system=k, **score(fx[m], x.actual[m], x.p0g[m], c)))
            y = so.merge(an[k][an[k].h == h][["market", "origin", "p0", "recommended"]], on=["market", "origin"])
            y["GRU"] = y[f"GRU_{'today' if k == 'Today' else 'v8'}"]
            y = y[keep(y, "market", "origin", "target")]
            fy = blend(y.GRU, y.p0g, y.recommended, y.p0, W[h])
            for per, m in [("Sep 2026", y.target == "2026-09-01"), ("Oct 2026", y.target == "2026-10-01"), ("Sep-Oct 2026", y.target.notna())]:
                rows.append(dict(set=f"{per} (backtest)", h=h, system=k, **score(fy[m], y.actual[m], y.p0g[m], c)))
    rp = pd.read_csv("outputs/realtime_replay/pairs.csv", parse_dates=["origin", "target"])
    ok = [((m, o) in (isobs_oct if o == pd.Timestamp("2026-08-01") else isobs)) and (m, t) in isobs
          for m, o, t in zip(rp.market, rp.origin, rp.target)]
    rp = rp[ok]
    for k, col in [("Today", "inflation_adjusted"), ("v8", "v8_replay")]:
        f = blend(rp.gru, rp.origin_price_gru, rp[col], rp.origin_price_analyst, W[1])
        for per, m in [("Sep 2026", rp.target == "2026-09-01"), ("Oct 2026", rp.target == "2026-10-01"), ("Sep-Oct 2026", rp.target.notna())]:
            rows.append(dict(set=f"{per} (published / replay)", h=1, system=k, **score(f[m], rp.actual[m], rp.origin_price_gru[m], c)))
    t = pd.DataFrame(rows)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    t.round(2).to_csv(Path(a.out) / f"summary_cushion{c:g}.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
