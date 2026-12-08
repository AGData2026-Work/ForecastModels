"""
Today's production (project at pack v6: lookback-6 GRU, analyst v6) vs pack v8 (lookback 6/9/12 GRU ensemble at 3 and 6
months, analyst v8), each blended 50/50 and with the owner's horizon weights (analyst 0.75 / 0.50 / 0.25 at 1 / 3 / 6
months; weighted geometric mean of the two predicted changes, applied to our origin price). 2026-11-19.

    python src/compare_today_v8.py --today-analyst <project>/outputs/joint_forecast/analyst_forecasts.csv \
        --v8-analyst outputs/joint_forecast/analyst_forecasts.csv --oct-runs outputs/oct2026_extend --out outputs/compare_today_v8

Sets scored:
  All years       every backtest pair (targets Jan 2017 to Sep 2026), production-check loader (revised actuals)
  Oct 2024+       targets Oct 2024 to Sep 2026
  Sep-Oct 2026    targets Sep and Oct 2026, actual = FEWS NET observed in the production panel (9 markets).
                  GRU 1 month: Sep from the h1 backtest (origin Aug), Oct from the serving model (origin Sep, cut
                  2026-09-01). GRU 3 and 6 months: reruns of cuts 2026-03-01 and 2026-06-01 on the current grid
                  (--oct-runs, one folder per lookback and horizon), because the shipped backtests end at Sep 2026.
                  Today = lookback 6; v8 = geometric mean of lookbacks 6, 9, 12. Same GRU forecasts for both at 1 month.
Writes summary.csv (n, MAE, MAPE, direction, vs naive) and pairs_sepoct.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from joint_forecast import revised_actuals  # noqa: E402
from metrics import diebold_mariano  # noqa: E402

OWNER = {1: 0.75, 3: 0.50, 6: 0.25}
EVEN = {1: 0.50, 3: 0.50, 6: 0.50}
BT = {"today": "outputs/d75_monthly_parity_pit/h{h}/predictions_paired.csv",
      "v8": "outputs/d75_monthly_parity_pit_lbens/h{h}/predictions_paired.csv"}
SEPOCT = pd.to_datetime(["2026-09-01", "2026-10-01"])


def blend(g, p0g, a, p0a, w):
    return p0g * np.exp((1 - w) * np.log(g / p0g) + w * np.log(a / p0a))


def score(y: pd.DataFrame, col: str) -> dict:
    e = (y[col] - y.actual).abs()
    nm = (y.naive - y.actual).abs().mean()
    d = np.sign(y[col] - y.p0g) == np.sign(y.actual - y.p0g)
    return dict(n=len(y), MAE=e.mean(), MAPE=100 * (e / y.actual).mean(), direction_pct=100 * d.mean(),
                vs_naive_pct=100 * (nm - e.mean()) / nm)


def backtest(an: pd.DataFrame, which: str, h: int) -> pd.DataFrame:
    g = pd.read_csv(BT[which].format(h=h), parse_dates=["origin"]).query("h == @h")
    g = revised_actuals(g, h)
    g["target"] = g.origin + pd.DateOffset(months=h)
    x = g.merge(an[an.h == h][["market", "origin", "p0", "recommended"]], on=["market", "origin"])
    return x.rename(columns={"origin_price": "p0g"})[["market", "origin", "target", "h", "p0g", "p0", "GRU", "recommended", "actual", "naive"]]


def sep_oct_gru(h: int, oct_runs: Path, obs: pd.Series) -> pd.DataFrame:
    if h == 1:
        g = pd.read_csv(BT["today"].format(h=1), parse_dates=["origin"]).query("h == 1")
        g = g[g.origin == "2026-08-01"][["market", "origin", "origin_price", "GRU"]]
        s = pd.read_csv("outputs/production_monthly_parity_serving/predictions/2026-11-06_origin2026-09.csv", parse_dates=["origin"])
        s = s.query("h == 1").rename(columns={"forecast_price": "GRU"})[["market", "origin", "origin_price", "GRU"]]
        g = pd.concat([g, s]).rename(columns={"origin_price": "p0g"})
        g["GRU_today"] = g["GRU_v8"] = g.GRU
    else:
        parts = {}
        for lb in (6, 9, 12):
            f = pd.read_csv(oct_runs / f"lb{lb}_h{h}" / "predictions_paired.csv", parse_dates=["origin"]).query("h == @h")
            parts[lb] = f.set_index(["market", "origin"])
        g = parts[6][["origin_price", "GRU"]].rename(columns={"origin_price": "p0g", "GRU": "GRU_today"})
        g["GRU_v8"] = np.exp(np.log(pd.concat([parts[k].GRU for k in (6, 9, 12)], axis=1)).mean(axis=1))
        g = g.reset_index()
    g["h"] = h
    g["target"] = g.origin + pd.DateOffset(months=h)
    g = g[g.target.isin(SEPOCT)]
    g["actual"] = [obs.get((m, t), np.nan) for m, t in zip(g.market, g.target)]
    return g[g.actual.notna()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--today-analyst", required=True)
    ap.add_argument("--v8-analyst", required=True)
    ap.add_argument("--oct-runs", required=True)
    ap.add_argument("--panel", default="data/panel_monthly_gapfilled_pit.parquet")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    an = {k: pd.read_csv(p, parse_dates=["origin", "target"]) for k, p in [("today", a.today_analyst), ("v8", a.v8_analyst)]}
    p = pd.read_parquet(a.panel)
    p["date"] = pd.to_datetime(p.date)
    obs = p[p.price_flag == "observed"].set_index(["market", "date"]).price
    systems = [("Today, 50/50", "today", EVEN), ("Today, your weights", "today", OWNER),
               ("v8 pack, 50/50", "v8", EVEN), ("v8 rebuild, your weights", "v8", OWNER)]
    rows, sep = [], []
    for h in (1, 3, 6):
        bt = {k: backtest(an[k], k, h) for k in ("today", "v8")}
        keys = bt["today"][["market", "origin"]].merge(bt["v8"][["market", "origin"]])   # identical pairs for both
        so = sep_oct_gru(h, Path(a.oct_runs), obs)
        for lab, k, W in systems:
            x = bt[k].merge(keys)
            x["f"] = blend(x.GRU, x.p0g, x.recommended, x.p0, W[h])
            for per, lo, hi in [("All years", "2000-01-01", "2026-09-01"), ("Oct 2024 to Sep 2026", "2024-10-01", "2026-09-01")]:
                rows.append(dict(set=per, h=h, system=lab, **score(x[(x.target >= lo) & (x.target <= hi)], "f")))
            for comp, col in [("GRU alone", "GRU"), ("Analyst alone", "recommended")]:
                if W is OWNER:
                    rows.append(dict(set="All years", h=h, system=f"{comp} ({k})", **score(x, col)))
            y = so.merge(an[k][an[k].h == h][["market", "origin", "p0", "recommended"]], on=["market", "origin"])
            y["GRU"] = y[f"GRU_{k}"]
            y["naive"] = y.p0g
            y["f"] = blend(y.GRU, y.p0g, y.recommended, y.p0, W[h])
            rows.append(dict(set="Sep-Oct 2026", h=h, system=lab, **score(y, "f")))
            if W is OWNER:
                rows.append(dict(set="Sep-Oct 2026", h=h, system=f"GRU alone ({k})", **score(y, "GRU")))
                rows.append(dict(set="Sep-Oct 2026", h=h, system=f"Analyst alone ({k})", **score(y, "recommended")))
            sep.append(y.assign(system=lab))
        # significance: v8 rebuild (your weights) vs today (your weights), and vs v8 pack 50/50, all years
        x8 = bt["v8"].merge(keys).sort_values(["market", "origin"]); xt = bt["today"].merge(keys).sort_values(["market", "origin"])
        f8w = blend(x8.GRU, x8.p0g, x8.recommended, x8.p0, OWNER[h]); f8e = blend(x8.GRU, x8.p0g, x8.recommended, x8.p0, EVEN[h])
        ftw = blend(xt.GRU, xt.p0g, xt.recommended, xt.p0, OWNER[h])
        rows.append(dict(set="DM p (all years)", h=h, system="v8 yours vs today yours",
                         n=len(x8), MAE=diebold_mariano(x8.actual.values, f8w.values, ftw.values, h, groups=x8.market.values)["dm_p"]))
        rows.append(dict(set="DM p (all years)", h=h, system="v8 yours vs v8 50/50",
                         n=len(x8), MAE=diebold_mariano(x8.actual.values, f8w.values, f8e.values, h, groups=x8.market.values)["dm_p"]))
        naive = bt["v8"].merge(keys)
        naive = naive[naive.target <= "2026-09-01"]
        rows.append(dict(set="All years", h=h, system="No change", **score(naive.assign(f=naive.naive), "f")))
        rows.append(dict(set="Sep-Oct 2026", h=h, system="No change", **score(so.assign(naive=so.p0g, f=so.p0g), "f")))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(rows).drop_duplicates(["set", "h", "system"])
    t.round(3).to_csv(out / "summary.csv", index=False)
    pd.concat(sep).round(3).to_csv(out / "pairs_sepoct.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
