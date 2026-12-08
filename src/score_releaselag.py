"""
Release-lag experiment (owner request, 2026-11-09): FEWS NET's month o is not out on the forecast date, so the latest
real price is month o-1. Two ways to still forecast the usual targets o+1, o+3, o+6, GRU only, scored on the same pairs:

  direct     a model per longer horizon, forecasting k+1 months ahead from o-1: 2, 4 and 7 months
             (outputs/h2_20261109/backtest h=2; outputs/releaselag_20261109/direct_h4 h=4, direct_h7 h=7; each the
             production config with that one horizon added, --require-horizons k+1)
  recursive  the production 1 / 3 / 6-month models with month o's price filled by our own 1-month forecast of it
             (made from o-1; outputs/d75_monthly_parity_pit/h1), also for each market's upstream market
             (src/run.py --recursive-nowcast; outputs/releaselag_20261109/recursive_h{1,3,6}/predictions_recursive.csv,
             median over the 7 seeds). Training is unchanged.
  on time    reference: the same 1 / 3 / 6-month models with month o's real price (what we get when FEWS NET is on
             time; the normal predictions of the same recursive runs, same weights)

Benchmark: do-nothing from the last real price (o-1) for direct and recursive; from o for on time. Margin over naive =
1 - MAE / naive MAE (positive = better). Direct vs recursive: mean over target months of the difference in absolute error,
Newey-West t with k lags (overlapping targets). Pairs: the target month, market and k where all three forecasts exist.
Writes releaselag_summary.csv, releaselag_rows.csv, nowcast_quality.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RL = "outputs/releaselag_20261109"
DIRECT = {1: ("outputs/h2_20261109/backtest/predictions_paired.csv", 2),
          3: (f"{RL}/direct_h4/predictions_paired.csv", 4),
          6: (f"{RL}/direct_h7/predictions_paired.csv", 7)}
PERIODS = [("All years", "2000-01-01", "2100-01-01"), ("2019-24", "2019-01-01", "2024-12-31"),
           ("Oct 2024-Sep 2026", "2024-10-01", "2100-01-01"), ("2026 (Jan-Sep)", "2026-01-01", "2100-01-01")]


def nw_t(d: np.ndarray, lags: int) -> float:
    d = d - 0.0
    m = d.mean()
    x = d - m
    n = len(x)
    v = x @ x / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (x[k:] @ x[:-k]) / n
    return float(m / np.sqrt(v / n)) if v > 0 else np.nan


def pairs(k: int) -> pd.DataFrame:
    path, hd = DIRECT[k]
    d = pd.read_csv(path, parse_dates=["origin"]).query("h == @hd")
    d["target"] = d.origin + pd.DateOffset(months=hd)
    d = d[["market", "target", "actual", "origin_price", "GRU"]].rename(
        columns={"GRU": "direct", "origin_price": "last_real_price"})
    r = pd.read_csv(f"{RL}/recursive_h{k}/predictions_recursive.csv", parse_dates=["origin"]).query("h == @k")
    r = r.groupby(["origin", "market"], as_index=False).agg(
        recursive=("pred", "median"), nowcast=("nowcast_origin_price", "first"),
        last_real_price_r=("last_real_price", "first"), actual_r=("actual", "first"),
        upstream_nowcast_missing=("upstream_nowcast_missing", "first"))
    r["target"] = r.origin + pd.DateOffset(months=k)
    o = pd.read_csv(f"{RL}/recursive_h{k}/predictions_paired.csv", parse_dates=["origin"]).query("h == @k")
    o["target"] = o.origin + pd.DateOffset(months=k)
    o = o[["market", "target", "origin_price", "GRU"]].rename(columns={"GRU": "on_time", "origin_price": "price_o"})
    x = d.merge(r, on=["market", "target"]).merge(o, on=["market", "target"])
    if not (np.allclose(x.actual, x.actual_r) and np.allclose(x.last_real_price, x.last_real_price_r)):
        raise SystemExit(f"k={k}: direct and recursive disagree on the actual or the last real price")
    x["k"] = k
    return x.drop(columns=["actual_r", "last_real_price_r"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=RL)
    a = ap.parse_args()
    out = Path(a.out)
    X = pd.concat([pairs(k) for k in (1, 3, 6)], ignore_index=True)
    X.round(3).to_csv(out / "releaselag_rows.csv", index=False)
    S = []
    for k in (1, 3, 6):
        for per, s0, s1 in PERIODS:
            q = X[(X.k == k) & (X.target >= s0) & (X.target <= s1)]
            if not len(q):
                continue
            e = {c: (q[c] - q.actual).abs() for c in ("direct", "recursive", "on_time", "last_real_price", "price_o")}
            row = {"target": f"{k} month{'s' if k > 1 else ''} after the missing month", "k": k, "period": per, "n": len(q)}
            for c, lab in [("direct", f"direct_h{DIRECT[k][1]}"), ("recursive", "recursive"), ("on_time", "on_time")]:
                row[f"{lab}_MAPE"] = 100 * (e[c] / q.actual).mean()
                row[f"{lab}_MAE"] = e[c].mean()
            row["naive_lag_MAPE"] = 100 * (e["last_real_price"] / q.actual).mean()
            row["naive_on_time_MAPE"] = 100 * (e["price_o"] / q.actual).mean()
            row["direct_MoN_pct"] = 100 * (1 - e["direct"].mean() / e["last_real_price"].mean())
            row["recursive_MoN_pct"] = 100 * (1 - e["recursive"].mean() / e["last_real_price"].mean())
            row["on_time_MoN_pct"] = 100 * (1 - e["on_time"].mean() / e["price_o"].mean())
            diff = (e["direct"] - e["recursive"]).groupby(q.target).mean().sort_index().to_numpy()
            row["recursive_minus_direct_MAE"] = -diff.mean()
            row["t_direct_vs_recursive"] = nw_t(diff, k)          # > 0: recursive better
            row["direct_bias_pct"] = 100 * ((q.direct - q.actual) / q.actual).mean()
            row["recursive_bias_pct"] = 100 * ((q.recursive - q.actual) / q.actual).mean()
            row["upstream_nowcast_missing_pct"] = 100 * q.upstream_nowcast_missing.mean()
            S.append(row)
    S = pd.DataFrame(S)
    S.round(2).to_csv(out / "releaselag_summary.csv", index=False)
    n = pd.read_csv("outputs/d75_monthly_parity_pit/h1/predictions_paired.csv", parse_dates=["origin"]).query("h == 1")
    n["target"] = n.origin + pd.DateOffset(months=1)
    nq = []
    for per, s0, s1 in PERIODS:
        q = n[(n.target >= s0) & (n.target <= s1)]
        nq.append({"period": per, "n": len(q), "nowcast_MAPE": 100 * ((q.GRU - q.actual).abs() / q.actual).mean(),
                   "naive_MAPE": 100 * ((q.naive - q.actual).abs() / q.actual).mean()})
    pd.DataFrame(nq).round(2).to_csv(out / "nowcast_quality.csv", index=False)
    pd.set_option("display.width", 260)
    print(S.round(1).to_string(index=False))
    print(pd.DataFrame(nq).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
