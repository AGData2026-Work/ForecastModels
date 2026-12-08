"""
Driver weights of the joint forecast: how much each driver moves the forecast, in each half (GRU, analyst) and in the
combined forecast, by horizon and by year (owner request, 2026-11-23; rough draft for the platform view).

    .venv/bin/python src/driver_weights.py --out outputs/driver_weights_20261123

Pushes (log change each driver adds to a forecast):
  GRU half      outputs/gru_attribution/pushes_by_forecast.csv (src/gru_attribution.py, integrated gradients on the
                serving model, 7 seeds; Jan 2017 to Aug 2026 origins). It describes today's serving model applied to
                past months, not each past forecast's model.
  Analyst half  his model run unchanged (src/analyst_inputs.run_model, as published) on data/analyst_inputs. His
                feature model is linear in clipped signals, so push = learned weight x clipped signal value, with the
                weights re-learned each month (COEF). 1 month = feature model; 3 and 6 months = regime switch:
                log RS = 0.25 FM + 0.25 V5 + 0.5 IW where the import window is open, else 0.5 FM + 0.5 V5
                (V5 = inflation + seasonal index; IW = seasonal index + import pull). Intercepts are reported as
                "Baseline drift", not as a driver.
  Joint         log joint change = (1 - w) GRU + w analyst, approved weights w = 0.75 / 0.5 / 0.25 at 1 / 3 / 6 months,
                so a joint push = (1 - w) GRU push + w analyst push, theme by theme.
Relevance of a driver = its mean absolute push over the forecasts in the cell, as a share of the sum over drivers
(baseline excluded). Themes are shared so both halves can be read side by side; drivers that only one half uses
show as 0 in the other.
Writes pushes_long.csv (market, origin, h, half, theme, push), relevance_by_h.csv, relevance_by_year.csv,
analyst_weights_by_year.csv (his learned standardised weights), data.json (for the interactive page).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from analyst_inputs import load_inputs, run_model  # noqa: E402

W = {1: 0.75, 3: 0.5, 6: 0.25}
GRU_THEME = {"Diesel": "Diesel", "Exchange rate": "Exchange rate", "Gap to import cost": "Import cost gap",
             "Rainfall and crop greenness": "Rainfall and crop greenness", "Recent price path": "Recent price path",
             "Time of year": "Time of year", "Upstream market price": "Producing-area prices",
             "Year-earlier prices": "Year-earlier prices"}
NAT_THEME = {"n_seas": "Time of year", "n_slope": "Weekly in-month signals", "n_lw": "Weekly in-month signals",
             "n_fx3": "Exchange rate", "n_upmove": "Producing-area prices", "n_upwk3": "Producing-area prices",
             "n_gapfree": "Import cost gap"}
IDIO_THEME = {"f_dev": "Recent price path", "f_idio_d1": "Recent price path", "f_spr": "Substitute crops",
              "f_seasrel": "Time of year", "f_idio_lw": "Weekly in-month signals", "f_idio_l2": "Weekly in-month signals",
              "f_rsorg": "Substitute crops"}
THEMES = ["Time of year", "Recent price path", "Weekly in-month signals", "Year-earlier prices", "Exchange rate",
          "Import cost gap", "Producing-area prices", "Rainfall and crop greenness", "Diesel", "Inflation", "Substitute crops"]


def analyst_pushes() -> pd.DataFrame:
    g = run_model(load_inputs("data/analyst_inputs"), True)
    pn, COEF = g["pn"], g["COEF"]
    pn = pn[pn.type == "White"].copy()
    out = []
    for h in (1, 3, 6):
        nf, idf = g["NAT_F"](h), g["IDIO_F"](h)
        C = COEF[COEF.h == h].set_index("origin")
        q = pn[pn.origin.isin(C.index) & pn.p0.notna()]
        for r in q.itertuples():
            c = C.loc[r.origin]
            fm = {}
            for j, f in enumerate(nf):
                x = np.nan_to_num(float(getattr(r, f)))
                th = NAT_THEME[f.rstrip("0123456789") if f.startswith("n_seas") else f]
                fm[th] = fm.get(th, 0.0) + c[f"nat_b_{j}"] * min(max(x, c[f"nat_lo_{j}"]), c[f"nat_hi_{j}"])
            for j, f in enumerate(idf):
                x = np.nan_to_num(float(getattr(r, f)))
                th = IDIO_THEME[f.rstrip("0123456789") if f.startswith("f_seasrel") else f]
                fm[th] = fm.get(th, 0.0) + c[f"idio_b_{j}"] * min(max(x, c[f"idio_lo_{j}"]), c[f"idio_hi_{j}"])
            fm["Baseline drift"] = c.nat_b0 + c.idio_b0
            v5 = {"Inflation": np.log1p(r.mom / 100) if pd.notna(r.mom) else 0.0,
                  "Time of year": np.log(getattr(r, f"si_t{h}") / r.si_next)}
            iw_open = pd.notna(getattr(r, f"IW_{h}"))
            if h == 1:
                parts = [(1.0, fm)]
            elif iw_open:
                seas = float(getattr(r, f"seas{h}"))
                pull = float(np.log(getattr(r, f"IW_{h}") / r.p0) - seas)
                parts = [(0.25, fm), (0.25, v5), (0.5, {"Time of year": seas, "Import cost gap": pull})]
            else:
                parts = [(0.5, fm), (0.5, v5)]
            tot = {}
            for wt, d in parts:
                for k, v in d.items():
                    tot[k] = tot.get(k, 0.0) + wt * v
            for k, v in tot.items():
                out.append({"market": r.market, "origin": r.origin, "h": h, "half": "Analyst", "theme": k, "push": v})
    return pd.DataFrame(out), COEF, g


def gru_pushes(path: str = "outputs/gru_attribution/pushes_by_forecast.csv") -> pd.DataFrame:
    p = pd.read_csv(path, parse_dates=["origin"])
    L = p.melt(id_vars=["market", "origin", "h"], value_vars=list(GRU_THEME), var_name="theme", value_name="push")
    L["theme"] = L.theme.map(GRU_THEME)
    b = p[["market", "origin", "h", "baseline"]].rename(columns={"baseline": "push"}).assign(theme="Baseline drift")
    return pd.concat([L, b], ignore_index=True).assign(half="GRU")


def relevance(L: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    x = L[L.theme != "Baseline drift"].copy()
    x["a"] = x.push.abs()
    m = x.groupby(by + ["theme"]).a.mean().unstack("theme").reindex(columns=THEMES).fillna(0.0)
    return (100 * m.div(m.sum(axis=1), axis=0)).round(2), (100 * m).round(3)   # share %, typical push in %


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/driver_weights_20261123")
    ap.add_argument("--gru", default="outputs/gru_attribution/pushes_by_forecast.csv",
                    help="GRU pushes from src/gru_attribution.py (rerun on the current panel to reach the latest origin)")
    ap.add_argument("--weights", default="0.75,0.5,0.25",
                    help="analyst weight at 1,3,6 months; production (D-78) uses 0.5,0.5,0.5")
    a = ap.parse_args()
    global W
    W = dict(zip((1, 3, 6), map(float, a.weights.split(","))))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    A, COEF, g = analyst_pushes()
    G = gru_pushes(a.gru)
    k = ["market", "origin", "h"]
    A["origin"] = pd.to_datetime(A.origin)
    common = A[k].drop_duplicates().merge(G[k].drop_duplicates(), on=k)
    A, G = A.merge(common, on=k), G.merge(common, on=k)
    P = pd.concat([A, G], ignore_index=True)
    piv = P.pivot_table(index=k + ["theme"], columns="half", values="push", aggfunc="sum").fillna(0.0).reset_index()
    piv["w"] = piv.h.map(W)
    J = piv.assign(push=(1 - piv.w) * piv.GRU + piv.w * piv.Analyst, half="Joint")[k + ["theme", "half", "push"]]
    P = pd.concat([P, J], ignore_index=True)
    P["year"] = pd.to_datetime(P.origin).dt.year
    P.round(6).to_csv(out / "pushes_long.csv", index=False)
    share_h, push_h = relevance(P, ["half", "h"])
    share_y, push_y = relevance(P, ["half", "h", "year"])
    share_h.to_csv(out / "relevance_by_h.csv"); share_y.to_csv(out / "relevance_by_year.csv")
    # his learned weights over time, standardised (weight x the signal's spread), averaged by year
    wy = []
    for h in (1, 3, 6):
        nf, idf = g["NAT_F"](h), g["IDIO_F"](h)
        C = COEF[COEF.h == h].copy()
        C["year"] = pd.to_datetime(C.origin).dt.year
        for j, f in enumerate(nf):
            C[f] = C[f"nat_b_{j}"] * (C[f"nat_hi_{j}"] - C[f"nat_lo_{j}"]) / 4
        for j, f in enumerate(idf):
            C[f] = C[f"idio_b_{j}"] * (C[f"idio_hi_{j}"] - C[f"idio_lo_{j}"]) / 4
        y = C.groupby("year")[nf + idf].mean().assign(h=h)
        y.columns = [c.rstrip("0123456789") if c.startswith(("n_seas", "f_seasrel")) else c for c in y.columns]
        wy.append(y)
    pd.concat(wy).round(5).to_csv(out / "analyst_weights_by_year.csv")
    n = P[P.half == "Joint"].groupby("h")[k].apply(lambda d: len(d.drop_duplicates())).to_dict()
    data = {"themes": THEMES, "weights": {str(h): W[h] for h in W}, "n_forecasts": {str(h): int(v) for h, v in n.items()},
            "period": [str(pd.to_datetime(P.origin).min().date()), str(pd.to_datetime(P.origin).max().date())],
            "by_h": {f"{hf}|{h}": {"share": share_h.loc[(hf, h)].tolist(), "push": push_h.loc[(hf, h)].tolist()}
                     for hf, h in share_h.index},
            "by_year": {f"{hf}|{h}": {"years": [int(y) for y in share_y.loc[(hf, h)].index],
                                       "share": share_y.loc[(hf, h)].values.T.tolist()}
                        for hf, h in {(a_, b_) for a_, b_, _ in share_y.index}}}
    # joint split: how much of each joint driver comes from each half
    sp = {}
    for h in (1, 3, 6):
        x = piv[(piv.h == h) & (piv.theme != "Baseline drift")]
        ga = ((1 - W[h]) * x.GRU).abs().groupby(x.theme).mean().reindex(THEMES).fillna(0)
        aa = (W[h] * x.Analyst).abs().groupby(x.theme).mean().reindex(THEMES).fillna(0)
        tot = (ga + aa).sum()
        sp[str(h)] = {"gru": (100 * ga / tot).round(2).tolist(), "analyst": (100 * aa / tot).round(2).tolist()}
    data["joint_split"] = sp
    json.dump(data, open(out / "data.json", "w"))
    pd.set_option("display.width", 250)
    print(share_h.round(1).to_string())
    print(json.dumps({"n": data["n_forecasts"], "period": data["period"]}))


if __name__ == "__main__":
    main()
