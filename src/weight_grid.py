"""
Analyst-weight grid for the joint forecast, today's production vs v8 (2026-11-20).

    python src/weight_grid.py --today-analyst outputs/compare_today_v8/analyst_forecasts_v6_today.csv \
        --v8-analyst outputs/joint_forecast/analyst_forecasts.csv --oct-runs outputs/oct2026_extend \
        --replay outputs/realtime_replay/pairs.csv --out outputs/weight_grid

Joint = our origin price x (GRU change)^(1-w) x (analyst change)^w, w = analyst weight 0.0 to 1.0 in 0.1 steps,
chosen separately for each horizon and each system. Pairs and actuals exactly as src/compare_today_v8.py.

Picking: lowest MAPE over all years (targets Jan 2017 to Sep 2026). That is in-sample, so a walk-forward check
re-picks w each calendar year using only targets before that year and scores the next year (2019 to Sep 2026).
Writes grid.csv (every w, every set), best.csv, walkforward.csv, comparison.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from compare_today_v8 import OWNER, EVEN, backtest, blend, score, sep_oct_gru  # noqa: E402
from metrics import diebold_mariano  # noqa: E402

GRID = np.round(np.arange(0, 1.0001, 0.1), 1)
SETS = [("All years", "2000-01-01", "2026-09-01"), ("2019 to Sep 2024", "2019-01-01", "2024-09-01"),
        ("Oct 2024 to Sep 2026", "2024-10-01", "2026-09-01")]


def mape(f, y):
    return 100 * float(((f - y).abs() / y).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--today-analyst", required=True)
    ap.add_argument("--v8-analyst", required=True)
    ap.add_argument("--oct-runs", required=True)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--panel", default="data/panel_monthly_gapfilled_pit.parquet")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    an = {"today": pd.read_csv(a.today_analyst, parse_dates=["origin", "target"]),
          "v8": pd.read_csv(a.v8_analyst, parse_dates=["origin", "target"])}
    p = pd.read_parquet(a.panel)
    p["date"] = pd.to_datetime(p.date)
    obs = p[p.price_flag == "observed"].set_index(["market", "date"]).price
    grid, best, wf, comp, store = [], {}, [], [], {}
    for h in (1, 3, 6):
        bt = {k: backtest(an[k], k, h) for k in an}
        keys = bt["today"][["market", "origin"]].merge(bt["v8"][["market", "origin"]])
        so = sep_oct_gru(h, Path(a.oct_runs), obs)
        for k in an:
            x = bt[k].merge(keys)
            x = x[x.target <= "2026-09-01"].sort_values(["market", "origin"]).reset_index(drop=True)
            y = so.merge(an[k][an[k].h == h][["market", "origin", "p0", "recommended"]], on=["market", "origin"])
            y["GRU"] = y[f"GRU_{k}"]
            store[(k, h)] = (x, y)
            for w in GRID:
                fx = blend(x.GRU, x.p0g, x.recommended, x.p0, w)
                for per, lo, hi in SETS:
                    s = (x.target >= lo) & (x.target <= hi)
                    grid.append(dict(system=k, h=h, w=w, set=per, MAPE=mape(fx[s], x.actual[s])))
                grid.append(dict(system=k, h=h, w=w, set="Sep-Oct 2026", MAPE=mape(blend(y.GRU, y.p0g, y.recommended, y.p0, w), y.actual)))
            g = pd.DataFrame([r for r in grid if r["system"] == k and r["h"] == h and r["set"] == "All years"])
            best[(k, h)] = float(g.loc[g.MAPE.idxmin(), "w"])
            # walk-forward: pick w on targets before year Y, score year Y
            for Y in range(2019, 2027):
                tr, te = x[x.target < f"{Y}-01-01"], x[(x.target >= f"{Y}-01-01") & (x.target < f"{Y + 1}-01-01")]
                if te.empty:
                    continue
                wy = min(GRID, key=lambda w: mape(blend(tr.GRU, tr.p0g, tr.recommended, tr.p0, w), tr.actual))
                f = blend(te.GRU, te.p0g, te.recommended, te.p0, wy)
                for lab, ww in [("walk-forward", None), ("owner", OWNER[h]), ("50/50", 0.5), ("best all years", best[(k, h)])]:
                    ff = f if ww is None else blend(te.GRU, te.p0g, te.recommended, te.p0, ww)
                    wf.append(dict(system=k, h=h, year=Y, scheme=lab, w=wy if ww is None else ww, n=len(te),
                                   abs_pct=float(((ff - te.actual).abs() / te.actual).sum())))
    g = pd.DataFrame(grid)
    wf = pd.DataFrame(wf)
    # full comparison: each system with owner weights, 50/50 and its own best weights
    schemes = {"owner": OWNER, "50/50": EVEN, "best": {h: None for h in (1, 3, 6)}}
    rp = pd.read_csv(a.replay, parse_dates=["origin", "target"])
    for h in (1, 3, 6):
        for k in ("today", "v8"):
            x, y = store[(k, h)]
            for sname, W in schemes.items():
                w = best[(k, h)] if sname == "best" else W[h]
                lab = f"{'Today' if k == 'today' else 'v8'}, {sname} ({w:g})"
                fx = blend(x.GRU, x.p0g, x.recommended, x.p0, w)
                for per, lo, hi in [SETS[0], SETS[2]]:
                    s = (x.target >= lo) & (x.target <= hi)
                    comp.append(dict(set=per, h=h, system=lab, **score(x[s].assign(f=fx[s]), "f")))
                comp.append(dict(set="Sep-Oct 2026 (backtest)", h=h, system=lab,
                                 **score(y.assign(naive=y.p0g, f=blend(y.GRU, y.p0g, y.recommended, y.p0, w)), "f")))
                if h == 1:   # real-time 1 month: today's published analyst forecast, v8 replayed on the day's inputs
                    acol = "inflation_adjusted" if k == "today" else "v8_replay"
                    f = blend(rp.gru, rp.origin_price_gru, rp[acol], rp.origin_price_analyst, w)
                    r = pd.DataFrame(dict(f=f, actual=rp.actual, naive=rp.origin_price_gru, p0g=rp.origin_price_gru))
                    comp.append(dict(set="Sep-Oct 2026 (as published / replay)", h=1, system=lab, **score(r, "f")))
            store[(k, h, "f")] = blend(x.GRU, x.p0g, x.recommended, x.p0, best[(k, h)])
        x8, xt = store[("v8", h)][0], store[("today", h)][0]
        assert (x8[["market", "origin"]].values == xt[["market", "origin"]].values).all()
        dm = diebold_mariano(x8.actual.values, store[("v8", h, "f")].values, store[("today", h, "f")].values, h,
                             groups=x8.market.values)["dm_p"]
        comp.append(dict(set="DM p, all years", h=h, system="v8 best vs today best", n=len(x8), MAE=dm))
        f8o = blend(x8.GRU, x8.p0g, x8.recommended, x8.p0, OWNER[h])
        dm = diebold_mariano(x8.actual.values, store[("v8", h, "f")].values, f8o.values, h, groups=x8.market.values)["dm_p"]
        comp.append(dict(set="DM p, all years", h=h, system="v8 best vs v8 owner", n=len(x8), MAE=dm))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    g.round(3).to_csv(out / "grid.csv", index=False)
    pd.DataFrame([dict(system=k, h=h, best_w=w) for (k, h), w in best.items()]).to_csv(out / "best.csv", index=False)
    wf.to_csv(out / "walkforward.csv", index=False)
    pd.DataFrame(comp).drop_duplicates(["set", "h", "system"]).round(3).to_csv(out / "comparison.csv", index=False)
    pd.set_option("display.width", 250)
    print(g.pivot_table(index=["system", "h", "w"], columns="set", values="MAPE").round(2).to_string())
    print(best)
    s = wf.groupby(["system", "h", "scheme"]).agg(n=("n", "sum"), abs_pct=("abs_pct", "sum"))
    print((100 * s.abs_pct / s.n).round(2).unstack().to_string())
    print(wf[wf.scheme == "walk-forward"].pivot_table(index=["system", "h"], columns="year", values="w").to_string())


if __name__ == "__main__":
    main()
