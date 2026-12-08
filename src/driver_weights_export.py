"""
Export src/driver_weights.py results as the dashboard's four data files, JSON {rows, meta} (2026-11-23).

    .venv/bin/python src/driver_weights_export.py --dir outputs/driver_weights_20261123

Drivers are folded to nine for the charts: the eight largest themes plus "Other" (diesel, inflation, substitute crops;
each at most 4.4% of any half at any horizon). Shares add, so a folded share is the sum of its parts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

FOLD = {"Diesel": "Other", "Inflation": "Other", "Substitute crops": "Other"}
ORDER = ["Time of year", "Recent price path", "Weekly in-month signals", "Year-earlier prices", "Exchange rate",
         "Import cost gap", "Producing-area prices", "Rainfall and crop greenness", "Other"]
W = {1: 0.75, 3: 0.5, 6: 0.25}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/driver_weights_20261123")
    a = ap.parse_args()
    d = Path(a.dir)
    code = [{"label": "driver_weights.py", "value": Path("src/driver_weights.py").read_text(), "type": "code", "lang": "python"},
            {"label": "driver_weights_export.py", "value": Path(__file__).read_text(), "type": "code", "lang": "python"}]
    P = pd.read_csv(d / "pushes_long.csv")
    P = P[P.theme != "Baseline drift"].copy()
    P["driver"] = P.theme.replace(FOLD)
    P["a"] = P.push.abs()
    # mean |push| per theme first (as in driver_weights.py), then fold by summing
    t = P.groupby(["half", "h", "year", "theme"]).a.mean().reset_index()
    t["driver"] = t.theme.replace(FOLD)
    ty = t.groupby(["half", "h", "year", "driver"]).a.sum().reset_index()
    ty["share_pct"] = 100 * ty.a / ty.groupby(["half", "h", "year"]).a.transform("sum")
    th = P.groupby(["half", "h", "theme"]).a.mean().reset_index()
    th["driver"] = th.theme.replace(FOLD)
    th = th.groupby(["half", "h", "driver"]).a.sum().reset_index()
    th["share_pct"] = 100 * th.a / th.groupby(["half", "h"]).a.transform("sum")
    th["typical_push_pct"] = 100 * th.a
    n = P[P.half == "Joint"].drop_duplicates(["market", "origin", "h"]).groupby("h").size().to_dict()
    span = f"forecast origins {P.origin.min()[:7]} to {P.origin.max()[:7]}"
    base = [{"label": "Forecasts", "value": ", ".join(f"{n[h]:,} at {h} month{'s' if h > 1 else ''}" for h in (1, 3, 6))},
            {"label": "Period", "value": span}]

    def rows(df, cols):
        df = df.copy()
        df["order"] = df.driver.map({k: i for i, k in enumerate(ORDER)})
        return df.sort_values([c for c in ["half", "h", "year"] if c in df] + ["order"])[cols].round(2).to_dict("records")

    out = {
        "relevance_by_horizon": rows(th.rename(columns={"h": "horizon"}).assign(h=th.h), ["half", "horizon", "driver", "share_pct", "typical_push_pct"]),
        "relevance_by_year": rows(ty.rename(columns={"h": "horizon"}).assign(h=ty.h), ["half", "horizon", "year", "driver", "share_pct"]),
    }
    # how much of each joint driver comes from each half: (1-w)|GRU push| and w|analyst push|, as shares of the joint total
    piv = P[P.half != "Joint"].pivot_table(index=["market", "origin", "h", "driver"], columns="half", values="push", aggfunc="sum").fillna(0).reset_index()
    piv["g"] = (1 - piv.h.map(W)) * piv.GRU.abs()
    piv["n"] = piv.h.map(W) * piv.Analyst.abs()
    s = piv.groupby(["h", "driver"])[["g", "n"]].mean().reset_index()
    tot = s.groupby("h")[["g", "n"]].transform("sum").sum(axis=1)
    s["from_gru_pct"], s["from_analyst_pct"] = 100 * s.g / tot, 100 * s.n / tot
    out["joint_split"] = rows(s.rename(columns={"h": "horizon"}).assign(h=s.h), ["horizon", "driver", "from_gru_pct", "from_analyst_pct"])
    out["joint_weights"] = [{"horizon": h, "analyst_pct": 100 * W[h], "gru_pct": 100 * (1 - W[h])} for h in (1, 3, 6)]
    for k, r in out.items():
        meta = base + code if k != "joint_weights" else [{"label": "Rule", "value": "Approved joint weights, owner decision of 18 Nov 2026"}] + code
        json.dump({"rows": r, "meta": meta}, open(d / f"{k}.json", "w"))
        print(k, len(r))


if __name__ == "__main__":
    main()
