"""
October 2026 forecasts against the October stand-ins (owner request, 2026-11-09). Provisional: FEWS NET had published
no October price (monthly or weekly) when this ran; rerun when it does, with --actual pointing at FEWS NET values.

    .venv/bin/python src/score_oct2026.py --out outputs/oct2026_score_20261109

Forecasts whose target is October 2026, one set per horizon, each as the production model (D-78 joint forecast: GRU x
analyst, geometric mean of the two changes) would have issued it at the origin:
  1 month  Sep -> Oct  outputs/joint_forecast/predictions/2026-11-06_origin2026-09.csv (published 6 Nov, Sep FEWS NET
                       prices on the corrected panel)
  3 months Jul -> Oct  src/proxy_sepoct_check.py forecasts(), set "rerun Jul -> Oct": GRU from the production checkpoint
                       of cut 2026-06-01 on the panel as it stood in July (point in time), analyst's Jul-origin forecast
  6 months Apr -> Oct  outputs/proxy_20261104/h6_joint_sep_oct.csv: GRU retrained at cut 2026-05-01, analyst's Apr origin
Actuals: the October stand-ins in the production panel (v14: AFEX for Dandume, Kano, Saminaka, Giwa (Tundun Saibu),
Kaura Namoda (Talata Mafara); the 2026 collector file for Potiskum, Biu (Lashe Money), Damaturu (Potiskum)), 8 markets.
Sensitivity: the same stand-ins re-levelled by how far September's stand-ins sat from FEWS NET's September figure in
the same market (panel v8 Sep vs FEWS NET Sep; Giwa and Saminaka, without a FEWS NET Sep, get the median ratio).
Naive = the price at the origin. Positive bias = forecast above the stand-in.
Writes rows.csv, summary.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

PANEL = "data/panel_monthly_gapfilled_pit.parquet"
V8 = "data/panel_monthly_gapfilled_pit_v8_202610.parquet"
H1 = "outputs/joint_forecast/predictions/2026-11-06_origin2026-09.csv"
H6 = "outputs/proxy_20261104/h6_joint_sep_oct.csv"
BACKTEST = "outputs/joint_forecast/backtest/20261106_raw_errors_mae_mape_vs_naive_revisedJulAug.csv"
OCT = pd.Timestamp("2026-10-01")


def forecasts() -> pd.DataFrame:
    a = pd.read_csv(H1).query("h == 1")
    a = pd.DataFrame({"horizon": "1 month (Sep -> Oct)", "h": 1, "market": a.market, "origin_price": a.origin_price_gru,
                      "gru": a.gru, "analyst": a.inflation_adjusted, "joint": a.joint, "lo80": a.lo80, "hi80": a.hi80})
    from proxy_sepoct_check import forecasts as f4
    b = f4()
    b = b[b.set == "rerun Jul -> Oct (3 months)"]
    b = pd.DataFrame({"horizon": "3 months (Jul -> Oct)", "h": 3, "market": b.market, "origin_price": b.origin_price,
                      "gru": b.gru, "analyst": b.analyst, "joint": b.joint, "lo80": b.lo80, "hi80": b.hi80})
    c = pd.read_csv(H6)
    c = c[(c.origin == "2026-04-01") & (c.target == "2026-10")]
    c = pd.DataFrame({"horizon": "6 months (Apr -> Oct)", "h": 6, "market": c.market, "origin_price": c.origin_price,
                      "gru": c.forecast_price, "analyst": c.recommended, "joint": c.joint, "lo80": c.lo80, "hi80": c.hi80})
    return pd.concat([a, b, c], ignore_index=True)


def actuals() -> pd.DataFrame:
    p = pd.read_parquet(PANEL)
    p["date"] = pd.to_datetime(p.date)
    o = p[(p.date == OCT) & p.price.notna()][["market", "price", "price_flag"]].rename(columns={"price": "actual"})
    sep = p[(p.date == "2026-09-01") & (p.price_flag == "observed")].set_index("market").price
    v8 = pd.read_parquet(V8)
    v8["date"] = pd.to_datetime(v8.date)
    s8 = v8[(v8.date == "2026-09-01") & v8.price.notna()].set_index("market").price
    r = (sep / s8).dropna()
    o["sep_fews_over_standin"] = o.market.map(r)
    o["ratio_used"] = o.sep_fews_over_standin.fillna(r[r.index.isin(o.market)].median())
    o["actual_relevelled"] = o.actual * o.ratio_used
    return o


def score(d: pd.DataFrame, col: str) -> dict:
    out = {"n": len(d)}
    for k in ("joint", "gru", "analyst", "naive"):
        f = d.origin_price if k == "naive" else d[k]
        out[f"{k}_MAE"] = (f - d[col]).abs().mean()
        out[f"{k}_MAPE"] = 100 * ((f - d[col]).abs() / d[col]).mean()
    out["joint_bias_pct"] = 100 * ((d.joint - d[col]) / d[col]).mean()
    out["MoN_MAE_pct"] = 100 * (1 - out["joint_MAE"] / out["naive_MAE"])
    out["inside80"] = f"{int(((d[col] >= d.lo80) & (d[col] <= d.hi80)).sum())} of {len(d)}"
    out["below80"] = int((d[col] < d.lo80).sum())
    up_a, up_f = d[col] > d.origin_price, d.joint > d.origin_price
    out["direction_right"] = f"{int((up_a == up_f).sum())} of {len(d)}"
    out["actual_rose"] = int(up_a.sum())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/oct2026_score_20261109")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = forecasts().merge(actuals(), on="market", how="inner")
    for k in ("joint", "gru", "analyst"):
        d[f"{k}_err_pct"] = 100 * (d[k] / d.actual - 1)
    d["naive_err_pct"] = 100 * (d.origin_price / d.actual - 1)
    d["inside80"] = (d.actual >= d.lo80) & (d.actual <= d.hi80)
    d.round(2).to_csv(out / "rows.csv", index=False)
    bt = pd.read_csv(BACKTEST).set_index(["h", "period"])
    S = []
    for (hz, h), g in d.groupby(["horizon", "h"]):
        for col, lab in [("actual", "stand-ins as in the panel"), ("actual_relevelled", "stand-ins re-levelled to FEWS NET Sep gap")]:
            S.append({"horizon": hz, "actual": lab, **score(g, col),
                      "backtest_joint_MAPE_all_years": bt.loc[(h, "All years"), "Joint MAPE"],
                      "backtest_joint_MAPE_Oct24_Aug26": bt.loc[(h, "Oct 2024-Aug 2026"), "Joint MAPE"],
                      "backtest_naive_MAPE_Oct24_Aug26": bt.loc[(h, "Oct 2024-Aug 2026"), "Naive MAPE"]})
    S = pd.DataFrame(S)
    S.round(1).to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.round(1).to_string(index=False))
    print(d[["horizon", "market", "origin_price", "joint", "lo80", "hi80", "actual", "joint_err_pct", "naive_err_pct",
             "inside80", "ratio_used"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
