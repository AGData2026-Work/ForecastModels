"""
Real-time replay of the 1-month joint forecast (2026-11-19): v8 rerun as if published on the day, against what was
actually published with today's production (v6 analyst).

    python src/realtime_replay.py --published <project>/outputs/joint_forecast/predictions \
        --vintage-oct <project>/data/panel_monthly_gapfilled_pit_v3_20261012.parquet --out outputs/realtime_replay

For each published origin (Aug 2026, published 12 Oct; Sep 2026, published 6 Nov) the analyst inputs are cut off
after the origin (src/analyst_truncation_test.py truncate) and the observed white prices are set to the panel vintage
used on the day (12 Oct vintage for Aug; the current panel, 6 Nov, for Sep). His model is run as v6 first: it must
reproduce the published Inflation Adjusted forecast, which shows the inputs are the day's. Then v8 is run on the same
inputs. The GRU at 1 month is the same model in today's production and v8, so the published GRU forecast is used as is.
Joint = owner weights (analyst 0.75 at 1 month), origin prices as published. Scored against FEWS NET observed prices
in the current panel.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from analyst_forecast import forecasts  # noqa: E402
from analyst_inputs import load_inputs  # noqa: E402
from analyst_truncation_test import truncate  # noqa: E402

W1 = 0.75
RUNS = [("2026-08-01", "2026-10-12.csv", "oct"), ("2026-09-01", "2026-11-06_origin2026-09.csv", "now")]


def vintage_inputs(D: dict, o: pd.Timestamp, panel: pd.DataFrame) -> dict:
    T = truncate(D, o)
    white = T["white"].copy()
    ob = panel[(panel.price_flag == "observed") & (panel.date <= o)]
    n = 0
    for m, t, p in zip(ob.market, ob.date, ob.price):
        if m in white.columns and t in white.index and abs(white.at[t, m] - p) > 0.005:
            white.at[t, m] = p
            n += 1
    T["white"] = white
    print(f"origin {o:%b %Y}: {n} white prices set to the day's vintage")
    return T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--published", required=True)
    ap.add_argument("--vintage-oct", required=True)
    ap.add_argument("--inputs", default="data/analyst_inputs")
    ap.add_argument("--panel", default="data/panel_monthly_gapfilled_pit.parquet")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D = load_inputs(a.inputs)
    rd = lambda f: pd.read_parquet(f).assign(date=lambda x: pd.to_datetime(x.date))
    panels = {"oct": rd(a.vintage_oct), "now": rd(a.panel)}
    obs = panels["now"].query("price_flag == 'observed'").set_index(["market", "date"]).price
    rows = []
    for o, f, v in RUNS:
        o = pd.Timestamp(o)
        pub = pd.read_csv(Path(a.published) / f, parse_dates=["origin"]).query("h == 1 and origin == @o")
        T = vintage_inputs(D, o, panels[v])
        an = {}
        for model in ("v6", "v8"):
            x = forecasts(T, model=model)
            an[model] = x[(x.h == 1) & (x.origin == o)].set_index("market")
        x = pub.set_index("market")
        x["p0_replay"] = an["v6"].p0
        x["v6_replay"] = an["v6"].recommended
        x["v8_replay"] = an["v8"].recommended
        rows.append(x.reset_index())
    d = pd.concat(rows)
    d["target"] = d.origin + pd.DateOffset(months=1)
    d["actual"] = [obs.get((m, t), np.nan) for m, t in zip(d.market, d.target)]
    d = d[d.actual.notna()].copy()
    g, p0g, p0a = d.gru, d.origin_price_gru, d.origin_price_analyst
    blend = lambda an: p0g * np.exp((1 - W1) * np.log(g / p0g) + W1 * np.log(an / p0a))
    d["today_published"] = blend(d.inflation_adjusted)
    d["v8_realtime"] = blend(d.v8_replay)
    d["v6_check_rel"] = d.v6_replay / d.inflation_adjusted - 1
    print("v6 replay vs published Inflation Adjusted, max relative difference:", float(d.v6_check_rel.abs().max()))
    out = []
    for lab, col in [("Today, as published", "today_published"), ("v8, real-time replay", "v8_realtime"),
                     ("No change", "origin_price_gru")]:
        e = (d[col] - d.actual).abs()
        ok = np.sign(d[col] - p0g) == np.sign(d.actual - p0g)
        for per, s in [("Sep 2026", d.target == "2026-09-01"), ("Oct 2026", d.target == "2026-10-01"), ("Sep-Oct 2026", d.target.notna())]:
            out.append(dict(system=lab, target=per, n=int(s.sum()), MAE=e[s].mean(), MAPE=100 * (e[s] / d.actual[s]).mean(),
                            direction_right=int(ok[s].sum()) if lab != "No change" else np.nan))
    t = pd.DataFrame(out)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    t.round(3).to_csv(Path(a.out) / "summary.csv", index=False)
    d.round(3).to_csv(Path(a.out) / "pairs.csv", index=False)
    print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
