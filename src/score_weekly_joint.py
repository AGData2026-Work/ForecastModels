"""
A weekly joint forecast, tested without changing the analyst's model (owner request, 2026-11-18).

    .venv/bin/python src/score_weekly_joint.py --out outputs/weekly_realweekly_20261118

The analyst's Inflation Adjusted model is monthly (vendor/analyst_v4, not edited). A weekly joint forecast can still be
formed the D-78 way: weekly origin price x geometric mean of the weekly GRU's predicted change and the analyst's predicted
change over the matching horizon (4 weeks <-> 1 month, 13 <-> 3, 26 <-> 6), using his latest forecast public by the weekly
origin (origin month a with the 15th of a+1 on or before the weekly origin date).
  weekly_joint   = p0_w * sqrt(GRU / p0_w * analyst / p0_analyst)
  analyst_weekly = p0_w * analyst / p0_analyst      (his monthly change applied to the weekly price)
Scored on the same forecasts against naive (the weekly origin price), MAE and MAPE, Diebold-Mariano within market.
Sets:
  history  D-68 weekly GRU backtest (outputs/production_fxdaily_pit_extended/GRU_unconditional), targets 2017-2024
  2024-26  the real-weekly reruns in --out ({quarterly,balance}_h{4,13,26}), when present
Writes weekly_joint_scores.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from metrics import diebold_mariano  # noqa: E402

K = {4: 1, 13: 3, 26: 6}
AN = "outputs/joint_forecast/analyst_forecasts.csv"


def attach_analyst(x: pd.DataFrame, an: pd.DataFrame) -> pd.DataFrame:
    an = an.copy()
    an["origin"] = pd.to_datetime(an.origin)
    an["public"] = an.origin + pd.DateOffset(months=1) + pd.DateOffset(days=14)   # 15th of the next month
    out = []
    for h, q in x.groupby("h"):
        a = an[an.h == K[h]][["market", "origin", "public", "p0", "recommended"]].rename(columns={"origin": "an_origin"})
        a = a.dropna(subset=["recommended"]).sort_values("public")
        q = q.sort_values("origin")
        m = pd.merge_asof(q, a, left_on="origin", right_on="public", by="market", direction="backward")
        out.append(m)
    x = pd.concat(out, ignore_index=True)
    x = x[x.recommended.notna() & ((x.origin - x.an_origin).dt.days <= 75)]     # his forecast at most ~2 months old
    x["analyst_weekly"] = x.origin_price * x.recommended / x.p0
    x["weekly_joint"] = x.origin_price * np.sqrt(x.GRU / x.origin_price * x.recommended / x.p0)
    return x


def score(x: pd.DataFrame, label: str, periods) -> list[dict]:
    R = []
    for per, s0, s1 in periods:
        for h, q in x[(x.target >= s0) & (x.target <= s1)].groupby("h"):
            q = q.sort_values(["market", "origin"])
            n = (q.naive - q.actual).abs().mean()
            r = {"set": label, "period": per, "h_weeks": h, "n": len(q)}
            for c in ["naive", "GRU", "analyst_weekly", "weekly_joint"]:
                r[f"{c}_MAPE"] = 100 * ((q[c] - q.actual).abs() / q.actual).mean()
                if c != "naive":
                    r[f"{c}_vs_naive_pct"] = 100 * (1 - (q[c] - q.actual).abs().mean() / n)
            r["p_joint_vs_GRU"] = diebold_mariano(q.actual.values, q.weekly_joint.values, q.GRU.values, h, groups=q.market.values)["dm_p"]
            r["p_joint_vs_naive"] = diebold_mariano(q.actual.values, q.weekly_joint.values, q.naive.values, h, groups=q.market.values)["dm_p"]
            R.append(r)
    return R


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/weekly_realweekly_20261118")
    a = ap.parse_args()
    an = pd.read_csv(AN)
    R = []
    h = pd.read_csv("outputs/production_fxdaily_pit_extended/GRU_unconditional/predictions_paired.csv", parse_dates=["origin"])
    h["target"] = h.origin + pd.to_timedelta(h.h * 7, unit="D")
    R += score(attach_analyst(h, an), "history: D-68 weekly GRU backtest",
               [("2017-2019", "2017-02-01", "2019-12-31"), ("2020-2024", "2020-01-01", "2024-12-31"),
                ("all", "2017-02-01", "2024-12-31")])
    for v in ("quarterly", "balance"):
        parts = []
        for hh in (4, 13, 26):
            f = Path(a.out) / f"{v}_h{hh}" / "predictions_paired.csv"
            if f.exists():
                z = pd.read_csv(f, parse_dates=["origin"])
                parts.append(z[z.h == hh])
        if parts:
            z = pd.concat(parts)
            z["target"] = z.origin + pd.to_timedelta(z.h * 7, unit="D")
            R += score(attach_analyst(z, an), f"2024-26 real weekly: {v}", [("Oct 2024-Oct 2026", "2024-10-01", "2100-01-01")])
    R = pd.DataFrame(R)
    R.round(3).to_csv(Path(a.out) / "weekly_joint_scores.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
