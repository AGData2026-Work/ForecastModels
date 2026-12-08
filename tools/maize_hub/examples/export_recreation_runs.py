"""
Write today's production and the v8 rebuild as hub forecast files (the standard CSV contract in hub/scoring.py).
Run from the v8 recreation folder so its src/ imports resolve:

    cd FEWSNET_v8_recreation && python ../maize_hub/examples/export_recreation_runs.py --out ../maize_hub_seed --weights 0.75,0.5,0.25

Rows written per system:
  backtest   walk-forward pairs with targets up to Aug 2026 (production-check loader), plus Sep and Oct 2026 targets
             (h1: Aug backtest origin and the Sep serving model; h3/h6: the cut reruns in outputs/oct2026_extend)
  realtime   1 month, origins Aug and Sep 2026: Today as published, v8 replayed on the vintage of the day
             (outputs/realtime_replay/pairs.csv). origin_observed comes from the vintage of the day (12 Oct for Aug).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from compare_today_v8 import backtest, blend, sep_oct_gru  # noqa: E402

AN = {"today": "outputs/compare_today_v8/analyst_forecasts_v6_today.csv", "v8": "outputs/joint_forecast/analyst_forecasts.csv"}
OCT_PANEL = ("/Users/augmentumadvisory/Desktop/NeuralNetworks/20260818_Maize_RNN_GRU_Challenger_Rebuild_v1/"
             "data/panel_monthly_gapfilled_pit_v3_20261012.parquet")
COLS = ["market", "origin", "target", "h", "kind", "source", "origin_price", "forecast", "gru", "analyst", "analyst_origin_price"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="0.75,0.5,0.25")
    a = ap.parse_args()
    W = dict(zip((1, 3, 6), (float(x) for x in a.weights.split(","))))
    rd = lambda f: pd.read_parquet(f).assign(date=lambda x: pd.to_datetime(x.date))
    p = rd("data/panel_monthly_gapfilled_pit.parquet")
    obs = p[p.price_flag == "observed"].set_index(["market", "date"]).price
    oct_obs = set(rd(OCT_PANEL).query("price_flag == 'observed'").set_index(["market", "date"]).index)
    cur_obs = set(obs.index)
    an = {k: pd.read_csv(v, parse_dates=["origin", "target"]) for k, v in AN.items()}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rp = pd.read_csv("outputs/realtime_replay/pairs.csv", parse_dates=["origin", "target"])
    for k in ("today", "v8"):
        parts = []
        for h in (1, 3, 6):
            x = backtest(an[k], k, h)
            x = x[x.target < "2026-09-01"]
            x = x.assign(forecast=blend(x.GRU, x.p0g, x.recommended, x.p0, W[h]), source="walk-forward")
            so = sep_oct_gru(h, Path("outputs/oct2026_extend"), obs)
            y = so.merge(an[k][an[k].h == h][["market", "origin", "p0", "recommended"]], on=["market", "origin"])
            y["GRU"] = y[f"GRU_{k}"]
            y = y.assign(forecast=blend(y.GRU, y.p0g, y.recommended, y.p0, W[h]), source="Sep-Oct 2026 extension")
            for d in (x, y):
                parts.append(d.rename(columns={"p0g": "origin_price", "GRU": "gru", "recommended": "analyst",
                                               "p0": "analyst_origin_price"}).assign(kind="backtest", h=h))
        col = "inflation_adjusted" if k == "today" else "v8_replay"
        r = rp.assign(forecast=blend(rp.gru, rp.origin_price_gru, rp[col], rp.origin_price_analyst, W[1]),
                      origin_price=rp.origin_price_gru, analyst=rp[col], analyst_origin_price=rp.origin_price_analyst,
                      kind="realtime", source="as published" if k == "today" else "replay on the vintage of the day")
        r["origin_observed"] = [(m, o) in (oct_obs if o == pd.Timestamp("2026-08-01") else cur_obs)
                                for m, o in zip(r.market, r.origin)]
        parts.append(r)
        f = pd.concat(parts, ignore_index=True)
        f["origin_observed"] = f.get("origin_observed")
        f = f[COLS + ["origin_observed"]]
        f.loc[f.kind == "backtest", "origin_observed"] = np.nan    # backtests: use the run's vintage flag
        name = out / f"{k}_w{a.weights.replace(',', '_')}.csv"
        f.to_csv(name, index=False, date_format="%Y-%m-%d")
        print(name, len(f), f.groupby(["kind", "h"]).size().to_dict())


if __name__ == "__main__":
    main()
