"""
GRU-only 2-month horizon: backtest and the July -> September 2026 forecast (owner workplan 2026-11-09, phases 3 and 6;
the analyst's model has no 2-month forecast yet, so this is the GRU alone).

    .venv/bin/python src/score_h2_gru.py --out outputs/h2_20261109

Backtest: outputs/h2_20261109/backtest (configs/_checks/build3_monthly_parity_h2_20261109.yaml, run with
--require-horizons 2), scored on its own 2-month pairs against the do-nothing forecast, next to the production GRU's 1-, 3-
and 6-month backtests (outputs/d75_monthly_parity_pit/h{1,3,6}), all on the production panel. MAPE and MAE; margin over
naive = 1 - GRU MAE / naive MAE (positive = GRU better).

July -> September: the 2-month model trained at cut 2026-06-01 on the data as known in July (configs/_checks/
build3_monthly_parity_h2_july2026.yaml), forecast from the July panel (outputs/h2_20261109/july2026_cut20260601/predictions).
80% range from the backtest's past 2-month misses known by the forecast date (target month at or before July 2026),
pooled over markets, the production method at 2 months. Actual = September in the production panel: FEWS NET observed
for 9 markets; Giwa and Saminaka have stand-ins (AFEX), shown but kept out of the headline.
For comparison, the GRU's other forecasts of September 2026: 1 month from Aug (published 12 Oct), 3 months from Jun and
6 months from Mar (point-in-time reruns of 4 Nov).
Writes h2_backtest.csv, jul_sep_rows.csv, jul_sep_summary.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

BT2 = "outputs/h2_20261109/backtest/predictions_paired.csv"
BTP = "outputs/d75_monthly_parity_pit/h{h}/predictions_paired.csv"
JUL = "outputs/h2_20261109/july2026_cut20260601/predictions/2026-11-09.csv"
PANEL = "data/panel_monthly_gapfilled_pit.parquet"
SEP = pd.Timestamp("2026-09-01")
PERIODS = [("All years", "2000-01-01", "2100-01-01"), ("2019-24", "2019-01-01", "2024-12-31"),
           ("Oct 2024-Sep 2026", "2024-10-01", "2100-01-01"), ("2026 (Jan-Sep)", "2026-01-01", "2100-01-01")]


def load(path: str, h: int) -> pd.DataFrame:
    x = pd.read_csv(path, parse_dates=["origin"]).query("h == @h").copy()
    x["target"] = x.origin + pd.DateOffset(months=h)
    return x


def backtest() -> pd.DataFrame:
    rows = []
    for h, path in [(1, BTP.format(h=1)), (2, BT2), (3, BTP.format(h=3)), (6, BTP.format(h=6))]:
        x = load(path, h)
        for per, s0, s1 in PERIODS:
            q = x[(x.target >= s0) & (x.target <= s1)]
            ag, an = (q.GRU - q.actual).abs(), (q.naive - q.actual).abs()
            rows.append({"h": h, "period": per, "n": len(q), "GRU_MAE": ag.mean(), "GRU_MAPE": 100 * (ag / q.actual).mean(),
                         "naive_MAE": an.mean(), "naive_MAPE": 100 * (an / q.actual).mean(),
                         "MoN_MAE_pct": 100 * (1 - ag.mean() / an.mean()),
                         "bias_pct": 100 * ((q.GRU - q.actual) / q.actual).mean(),
                         "direction_pct": 100 * ((q.GRU > q.origin_price) == (q.actual > q.origin_price)).mean()})
    return pd.DataFrame(rows)


def other_sep() -> pd.DataFrame:
    a = pd.read_csv("outputs/joint_forecast/predictions/2026-10-12.csv").query("h == 1")
    out = [pd.DataFrame({"market": a.market, "h": 1, "forecast": a.gru, "origin_price": a.origin_price_gru})]
    from proxy_sepoct_check import forecasts as f4
    b = f4()
    b = b[b.set == "rerun Jun -> Sep (3 months)"]
    out.append(pd.DataFrame({"market": b.market, "h": 3, "forecast": b.gru, "origin_price": b.origin_price}))
    c = pd.read_csv("outputs/proxy_20261104/h6_joint_sep_oct.csv")
    c = c[(c.origin == "2026-03-01") & (c.target == "2026-09")]
    out.append(pd.DataFrame({"market": c.market, "h": 6, "forecast": c.forecast_price, "origin_price": c.origin_price}))
    return pd.concat(out, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/h2_20261109")
    a = ap.parse_args()
    out = Path(a.out)
    B = backtest()
    B.round(2).to_csv(out / "h2_backtest.csv", index=False)

    p = pd.read_parquet(PANEL)
    p["date"] = pd.to_datetime(p.date)
    act = p[(p.date == SEP) & p.price.notna()][["market", "price", "price_flag"]].rename(columns={"price": "actual"})
    j = pd.read_csv(JUL).query("h == 2")[["market", "origin_price", "forecast_price"]].rename(columns={"forecast_price": "forecast"})
    bt = load(BT2, 2)
    e = np.log(bt.actual / bt.GRU)[bt.target <= pd.Timestamp("2026-07-01")]
    ql, qh = np.quantile(e, [0.10, 0.90])
    j["lo80"], j["hi80"] = j.forecast * np.exp(ql), j.forecast * np.exp(qh)
    j = j.merge(act, on="market", how="left")
    j["miss"] = j.forecast - j.actual
    j["miss_pct"] = 100 * (j.forecast / j.actual - 1)
    j["naive_miss_pct"] = 100 * (j.origin_price / j.actual - 1)
    j["inside80"] = (j.actual >= j.lo80) & (j.actual <= j.hi80)
    j["direction_right"] = (j.forecast > j.origin_price) == (j.actual > j.origin_price)
    j.round(2).to_csv(out / "jul_sep_rows.csv", index=False)

    o = other_sep().merge(act, on="market", how="inner")
    S = []
    obs = act[act.price_flag == "observed"].market
    for lab, d in [("2 months, Jul -> Sep (new)", j.rename(columns={})), *[(f"{h} month{'s' if h > 1 else ''}, GRU", g)
                                                                          for h, g in o.groupby("h")]]:
        d = d[d.market.isin(obs) & d.actual.notna()]
        S.append({"forecast": lab, "n": len(d), "MAE": (d.forecast - d.actual).abs().mean(),
                  "MAPE": 100 * ((d.forecast - d.actual).abs() / d.actual).mean(),
                  "naive_MAE": (d.origin_price - d.actual).abs().mean(),
                  "naive_MAPE": 100 * ((d.origin_price - d.actual).abs() / d.actual).mean(),
                  "bias_pct": 100 * ((d.forecast - d.actual) / d.actual).mean(),
                  "direction_right": f"{int(((d.forecast > d.origin_price) == (d.actual > d.origin_price)).sum())} of {len(d)}",
                  "inside80": f"{int(d.inside80.sum())} of {len(d)}" if "inside80" in d else ""})
    S = pd.DataFrame(S)
    S.round(2).to_csv(out / "jul_sep_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(B.round(1).to_string(index=False))
    print(f"range quantiles (log): {ql:.3f} {qh:.3f} from {len(e)} past 2-month misses")
    print(j.round(1).to_string(index=False))
    print(S.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
