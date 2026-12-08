"""
Score the weekly-exit GRU variants against production (owner request, 2026-11-13).

    .venv/bin/python src/score_weekly_exit.py --dir outputs/weeklyexit_20261113

Runs in --dir (each `src/run.py --require-horizons h`, same code, panel, grid and seeds):
  base_h{h}   production config rerun today (measures retraining noise against the shipped d75 backtest)
  last_h{h}   + log(last weekly quote / monthly mean) as a flat feature with its availability mask
  last2_h{h}  + log(mean of the last two weekly quotes / monthly mean)
Reference: outputs/d75_monthly_parity_pit/h{h} (the backtest the production checks use).

Every comparison uses the same (market, origin, h) forecasts: the intersection of all runs. Reported per period (target
month): MAE, MAPE, margin over naive (positive = better), bias, falls caught, and a Diebold-Mariano test of each variant
against the base rerun (Newey-West within market, src/metrics.py; negative stat favours the variant). The joint forecast
is rebuilt with each run's GRU (src/joint_forecast.py evaluate, analyst forecasts unchanged) and scored the same way.
Writes gru_scores.csv, joint_scores.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import joint_forecast as jf  # noqa: E402
from metrics import diebold_mariano  # noqa: E402

RUNS = {"d75 (shipped)": "outputs/d75_monthly_parity_pit/h{h}", "base rerun": "{d}/base_h{h}",
        "weekly exit: last": "{d}/last_h{h}", "weekly exit: last 2": "{d}/last2_h{h}"}
PERIODS = [("All years", "2000-01-01", "2100-01-01"), ("2019-24", "2019-01-01", "2024-12-31"),
           ("Oct 2024-Oct 2026", "2024-10-01", "2100-01-01")]


def load(d: str, h: int) -> pd.DataFrame:
    parts = []
    for lab, pat in RUNS.items():
        x = pd.read_csv(Path(pat.format(d=d, h=h)) / "predictions_paired.csv", parse_dates=["origin"]).query("h == @h")
        parts.append(x[["market", "origin", "actual", "naive", "origin_price", "GRU"]].rename(columns={"GRU": lab}))
    k = ["market", "origin"]
    x = parts[0]
    for p in parts[1:]:
        x = x.merge(p[k + [p.columns[-1]]], on=k, how="inner")
    x["target"] = x.origin + pd.DateOffset(months=h)
    return x.sort_values(["market", "origin"])


def table(x: pd.DataFrame, cols: list[str], h: int, ref: str) -> list[dict]:
    rows = []
    for per, s0, s1 in PERIODS:
        q = x[(x.target >= s0) & (x.target <= s1)].sort_values(["market", "origin"])
        if not len(q):
            continue
        n_mae = (q.naive - q.actual).abs().mean()
        for c in cols:
            e = (q[c] - q.actual)
            r = {"h": h, "period": per, "model": c, "n": len(q), "MAE": e.abs().mean(),
                 "MAPE": 100 * (e.abs() / q.actual).mean(), "vs_naive_pct": 100 * (1 - e.abs().mean() / n_mae),
                 "bias_pct": 100 * (e / q.actual).mean(),
                 "falls_caught_pct": 100 * ((q[c] < q.origin_price) & (q.actual < q.origin_price)).sum()
                 / max(1, (q.actual < q.origin_price).sum())}
            if c != ref:
                dm = diebold_mariano(q.actual.values, q[c].values, q[ref].values, h, groups=q.market.values)
                r.update({"dm_stat_vs_" + ref: dm["dm_stat"], "dm_p_vs_" + ref: dm["dm_p"]})
            dmn = diebold_mariano(q.actual.values, q[c].values, q.naive.values, h, groups=q.market.values)
            r.update({"dm_p_vs_naive": dmn["dm_p"]})
            rows.append(r)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/weeklyexit_20261113")
    ap.add_argument("--analyst", default="outputs/joint_forecast/analyst_forecasts.csv")
    a = ap.parse_args()
    d = Path(a.dir)
    G, J = [], []
    an = jf.load_analyst(a.analyst)
    for h in (1, 3, 6):
        x = load(a.dir, h)
        G += table(x, list(RUNS), h, "base rerun")
        # joint with each run's GRU, on the same forecasts
        y = x.merge(an[an.h == h][["market", "origin", "p0", "recommended"]], on=["market", "origin"])
        for lab in RUNS:
            y["joint: " + lab] = jf.combine(y[lab], y.origin_price, y.recommended, y.p0)
        J += table(y, ["joint: " + lab for lab in RUNS], h, "joint: base rerun")
    G, J = pd.DataFrame(G), pd.DataFrame(J)
    G.round(4).to_csv(d / "gru_scores.csv", index=False)
    J.round(4).to_csv(d / "joint_scores.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["h", "period", "model", "n", "MAPE", "vs_naive_pct", "bias_pct", "falls_caught_pct", "dm_stat_vs_base rerun",
            "dm_p_vs_base rerun", "dm_p_vs_naive"]
    print(G[cols].round(3).to_string(index=False))
    J.columns = [c.replace("joint: base rerun", "base rerun") for c in J.columns]
    print(J[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
