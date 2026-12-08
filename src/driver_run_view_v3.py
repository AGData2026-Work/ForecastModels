"""
Driver view v3 (owner request, 2026-11-23): white page, plain-English names and texts, and for every driver which of the
two models its effect comes from. Same numbers as v2 (src/driver_run_view.py, whose data loading it reuses).

    .venv/bin/python src/driver_run_view_v3.py --dir outputs/driver_view_20261123 \
        --out outputs/driver_view_20261123/20261123_Augmentum_Dashboard_FEWSNET-JointForecastDrivers_v3.html

Changes from v2:
- Driver names in plain words (NAME below); texts rewritten in short sentences.
- "Cost of imported maize" now describes the signal the analyst's model actually uses: the national average white price
  (geometric mean of his 15 white series, NATW) against import cost at the street naira rate (IPP0), in force while
  imports are duty-free (his GAP_FREE). v2 compared each market's own price with import cost at the official rate,
  which is not what either half reads for this driver and read as a contradiction at Kano.
- Model split per driver: GRU part = 0.5 x |GRU effect|, analyst part = 0.5 x |analyst effect| (markets averaged
  first for "all markets"), shown as shares of their sum. Where the two halves point opposite ways they partly cancel,
  so the joint effect is smaller than the two parts together; the text says so when it happens.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from analyst_inputs import load_inputs, run_model  # noqa: E402
from driver_run_view import AVG, FOLD, MON, ORDER, PUB, load_facts, mname, ngn, pct, spush  # noqa: E402

NAME = {"Time of year": "Season", "Recent price path": "Recent price trend", "Weekly in-month signals": "Weekly prices",
        "Year-earlier prices": "Price a year ago", "Exchange rate": "Naira exchange rate",
        "Import cost gap": "Cost of imported maize", "Producing-area prices": "Prices in farming areas",
        "Rainfall and crop greenness": "Rain and crop health", "Other": "Other (diesel, inflation, sorghum)"}


def pc0(x) -> str:
    return f"{abs(100 * x):.0f}%"


def effect(push) -> str:
    if abs(push) < 0.0005:
        return " Effect on the forecast: almost none."
    return f" Effect on the forecast: pushes it {'up' if push > 0 else 'down'} {pct(push)}."


def say(d, f, push, o, h, where, here) -> str:
    """where: 'Kano, Dawanau' or 'these 11 markets'; here: True for one market."""
    T = mname(o + pd.DateOffset(months=h))
    Om = MON[o.month - 1]
    Ofrom = Om if o.year == (o + pd.DateOffset(months=h)).year else mname(o)
    g = lambda a, b: a / b - 1 if np.isfinite(a) and np.isfinite(b) and b else np.nan
    if d == "Time of year":
        s = f["season%d" % h]
        tm = (o + pd.DateOffset(months=h)).month
        why = (" as the new harvest reaches the markets" if s < 0 and tm in (9, 10, 11, 12) else
               " as stocks from the last harvest run low" if s > 0 and tm in (1, 2, 3, 4, 5, 6, 7, 8) else "")
        txt = (f"At {where}, prices usually stay about the same from {Ofrom} to {T}." if abs(s) < 0.01 else
               f"At {where}, prices usually {'drop' if s < 0 else 'rise'} about {pc0(s)} from {Ofrom} to {T}{why}.")
        if abs(push) > 0.003 and (abs(s) < 0.01 or np.sign(push) != np.sign(s)):
            txt += f" The models still expect the season to pull prices {'down' if push < 0 else 'up'} a little."
        if abs(f["season_prev"]) > 0.03 and np.isfinite(f["p1"]) and np.isfinite(f["p0"]):
            act = g(f["p0"], f["p1"])
            if np.sign(act) != np.sign(f["season_prev"]):
                txt += (f" {Om} broke the pattern: prices went {'up' if act > 0 else 'down'} {pc0(act)}, when they "
                        f"normally go {'down' if f['season_prev'] < 0 else 'up'} about {pc0(f['season_prev'])}.")
        return txt + effect(push)
    if d == "Recent price path":
        c3, lv = g(f["p0"], f["p3"]), g(f["p0"], f["avg12"])
        txt = (f"Prices went {'up' if c3 > 0 else 'down'} {pc0(c3)} over the last three months, to {ngn(f['p0'])}"
               f"{' on average' if not here else ''}. That is {pc0(lv)} {'above' if lv > 0 else 'below'} the average of the past year.")
        if abs(push) > 0.002:
            txt += (" The models expect some of this trend to carry on." if np.sign(push) == np.sign(c3)
                    else f" The models expect prices to settle back a little from {'this high' if c3 > 0 else 'this low'}.")
        return txt + effect(push)
    if d == "Weekly in-month signals":
        if not here:
            gp = f.get("wk_gap", np.nan)
            if not np.isfinite(gp):
                return f"Too few weekly prices were reported in {Om} to say much." + effect(push)
            return (f"On average, the last weekly price in {Om} was {pct(gp)} {'above' if gp > 0 else 'below'} the "
                    f"{Om} average. Prices ended the month going {'up' if gp > 0 else 'down'}." + effect(push))
        if f["wk_n"] < 2:
            return f"Too few weekly prices were reported for {where} in {Om} to say much." + effect(push)
        gp = g(f["wk_last"], f["wk_mean"])
        return (f"The last price in {Om} was {ngn(f['wk_last'])}, {pc0(gp)} {'above' if gp > 0 else 'below'} the {Om} "
                f"average of {ngn(f['wk_mean'])}. Prices ended the month going {'up' if gp > 0 else 'down'}." + effect(push))
    if d == "Year-earlier prices":
        c = g(f["p0"], f["p12"])
        return (f"A year ago, in {mname(o - pd.DateOffset(months=12))}, the price was {ngn(f['p12'])}"
                f"{' on average' if not here else ''}. Today's price is {pc0(c)} {'higher' if c > 0 else 'lower'}." + effect(push))
    if d == "Exchange rate":
        c3, c12 = g(f["fx0"], f["fx3"]), g(f["fx0"], f["fx12"])
        st = c12 < 0
        txt = (f"In {Om}, one US dollar cost about ₦{f['fx0']:,.0f}. The naira is {pc0(c12)} {'stronger' if st else 'weaker'} "
               f"than a year ago. A {'stronger' if st else 'weaker'} naira makes imported food, fuel and fertiliser "
               f"{'cheaper' if st else 'dearer'}, which {'eases' if st else 'adds to'} the pressure on maize prices.")
        if abs(push) > 0.003 and np.sign(push) != np.sign(c12):
            txt += f" Even so, the models read the exchange rate as pushing prices {'up' if push > 0 else 'down'} this time."
        return txt + effect(push)
    if d == "Import cost gap":
        gf = f.get("gapfree", 0.0)
        if np.isfinite(gf) and gf != 0:
            txt = (f"Across Nigeria, local maize (about {ngn(f['nat_p'])} on average) is {pc0(np.expm1(gf))} "
                   f"{'cheaper' if gf < 0 else 'dearer'} than imported maize would be (about {ngn(f['ipp_par'])}, at the "
                   f"street dollar rate). " + ("That leaves room for local prices to rise." if gf < 0 else
                                               "Imports can hold local prices down."))
            if here:
                txt += f" The models use this national comparison, so it applies to {where} too (local price {ngn(f['p0'])})."
        else:
            gp = g(f["p0"], f["parity"])
            txt = (f"Imported maize would cost about {ngn(f['parity'])}; local maize at {ngn(f['p0'])} is "
                   f"{pc0(gp)} {'dearer' if gp > 0 else 'cheaper'}.")
        return txt + effect(push)
    if d == "Producing-area prices":
        if not here:
            c = f["up_chg"]
            return (f"In the farming areas that supply these markets, prices went {'up' if c > 0 else 'down'} {pc0(c)} on "
                    f"average in {Om}. Changes there usually reach the big markets within weeks." + effect(push))
        if not f["up_market"] or not np.isfinite(f["up0"]):
            return f"{where} is itself a farming area, so there is no supplying market to watch." + effect(push)
        c1 = g(f["up0"], f["up1"])
        return (f"{f['up_market']} is the farming area that supplies {where}. Prices there went {'up' if c1 > 0 else 'down'} "
                f"{pc0(c1)} in {Om}, to {ngn(f['up0'])}." + effect(push))
    if d == "Rainfall and crop greenness":
        r, n, last = f["rain_anom"], f["ndvi_anom"], f["rain_last"]
        if np.isfinite(r) and np.isfinite(n) and abs(r) < 0.03 and abs(n) < 0.03:
            return f"Rain this season (April to {MON[last.month - 1]}) and crop health in {Om} are both close to normal." + effect(push)
        parts = []
        if np.isfinite(r):
            parts.append(f"Rain this season (April to {MON[last.month - 1]}) was {pc0(r)} {'above' if r > 0 else 'below'} normal")
        if np.isfinite(n):
            parts.append(f"crops looked {'greener' if n > 0 else 'less green'} than normal in {Om} (from satellite images)")
        return ((", and ".join(parts) + ".") if parts else "No recent rain data.") + effect(push)
    if d == "Other":
        parts = []
        if np.isfinite(f["infl"]):
            parts.append(f"general prices rose {f['infl']:.1f}% in {MON[(o - pd.DateOffset(months=1)).month - 1]}")
        if np.isfinite(f.get("sor3", np.nan)):
            parts.append("sorghum prices barely moved over three months" if abs(f["sor3"]) < 0.01 else
                         f"sorghum prices went {'up' if f['sor3'] > 0 else 'down'} {pc0(f['sor3'])} over three months")
        return ("Smaller items: " + "; ".join(parts) + "." if parts else "Smaller items: diesel, inflation, sorghum.") + effect(push)
    return effect(push)


def reason(d, f, push, typ, strong, o, h, here) -> str:
    Om = MON[o.month - 1]
    g = lambda a, b: a / b - 1 if np.isfinite(a) and np.isfinite(b) and b else np.nan
    if d == "Time of year":
        sv = abs(f["season%d" % h])
        if strong and sv >= 0.04: return "a big seasonal change is normally due over these months"
        if not strong and sv < 0.02: return "little seasonal change is normally due over these months"
    if d == "Recent price path":
        c3 = g(f["p0"], f["p3"])
        if strong and abs(c3) > 0.08: return f"prices moved {pc0(c3)} in three months"
        if not strong and abs(c3) < 0.04: return "prices have been steady"
        if not strong and abs(c3) > 0.08: return "two readings cancel out: the trend may carry on, but prices are also far from normal and may settle back"
    if d == "Weekly in-month signals":
        gp = f.get("wk_gap", np.nan) if not here else (g(f["wk_last"], f["wk_mean"]) if f["wk_n"] >= 2 else np.nan)
        if not strong and here and f["wk_n"] < 2: return f"few weekly prices were reported in {Om}"
        if strong and abs(gp) > 0.03: return f"prices jumped {pc0(gp)} within {Om}" if gp > 0 else f"prices fell {pc0(gp)} within {Om}"
        if not strong and abs(gp) < 0.015: return f"prices barely moved within {Om}"
    if d == "Year-earlier prices":
        c = g(f["p0"], f["p12"])
        if strong and abs(c) > 0.15: return f"today's price is {pc0(c)} {'above' if c > 0 else 'below'} last year's"
        if not strong and abs(c) < 0.08: return "today's price is close to last year's"
    if d == "Exchange rate":
        c3, c12 = g(f["fx0"], f["fx3"]), g(f["fx0"], f["fx12"])
        if strong and (abs(c3) > 0.05 or abs(c12) > 0.15): return "the naira has moved a lot"
        if not strong and abs(c3) < 0.03: return "the naira has been steady lately"
    if d == "Import cost gap":
        gf = f.get("gapfree", np.nan)
        if strong and abs(gf) > 0.15: return f"local maize is {pc0(np.expm1(gf))} {'cheaper' if gf < 0 else 'dearer'} than imports"
        if not strong and abs(gf) < 0.05: return "local maize costs about the same as imports"
    if d == "Producing-area prices":
        c = g(f["up0"], f["up1"]) if here else f["up_chg"]
        if not strong and here and not f.get("up_market"): return "this market has no supplying farming area in the data"
        if strong and abs(c) > 0.05: return f"prices in the farming area{'' if here else 's'} moved {pc0(c)} in {Om}"
        if not strong and abs(c) < 0.03: return f"prices in the farming area{'' if here else 's'} were steady"
    if d == "Rainfall and crop greenness":
        r, n = f["rain_anom"], f["ndvi_anom"]
        if strong and (abs(r) > 0.15 or abs(n) > 0.05): return "this season is far from normal"
        if not strong and abs(r) < 0.10 and abs(n) < 0.05: return "this season is close to normal"
    if d == "Other":
        return "these smaller items moved more than usual" if strong else "these smaller items were quiet"
    return (f"its effect ({spush(push)}) is about {abs(push) / typ:.1f} times its normal size" if strong
            else f"its effect ({spush(push)}) is well below its normal size ({100 * typ:.1f}%)")


def fs(v) -> str:
    return f"{v:.1f}%" if v < 2 else f"{v:.0f}%"


def why(d, share, usual, ratio, top, f, push, typ, o, h, here) -> str:
    u = f"{fs(share)} of the forecast; normally {fs(usual)}"
    if ratio >= 1.4:
        return f"Bigger than usual ({u}) because {reason(d, f, push, typ, True, o, h, here)}."
    if ratio <= 0.6:
        return f"Smaller than usual ({u}) because {reason(d, f, push, typ, False, o, h, here)}."
    if usual > 0 and share / usual >= 1.3:
        return f"A bigger share than usual ({u}), mainly because the other drivers are quiet this month."
    if usual > 0 and share / usual <= 0.75:
        return f"A smaller share than usual ({u}), mainly because {NAME[top].lower()} is unusually big this month."
    return f"About normal ({u})."


def split_note(gp, ga, an) -> str:
    if ga + an < 1e-6:
        return "Neither model."
    if gp >= 99.5:
        return "Comes only from the GRU (the analyst's model does not use this)."
    if gp <= 0.5:
        return "Comes only from the analyst's model (the GRU does not use this)."
    return ""


def headline(pushes, total, p0, pf, o, h, where, gru_all) -> str:
    T = mname(o + pd.DateOffset(months=h))
    up = total > 0
    txt = (f"Prices at {where} are forecast to {'rise' if up else 'fall'} {pct(np.expm1(total))}, from {ngn(p0)} in "
           f"{MON[o.month - 1]} to about {ngn(pf)} in {T}.")
    s = pd.Series(pushes)
    toy = s["Time of year"]
    withn = s[np.sign(s) == np.sign(total)].sort_values(key=abs, ascending=False)
    against = s[np.sign(s) != np.sign(total)].sort_values(key=abs, ascending=False)
    lead = [k for k in withn.index[:3] if abs(withn[k]) >= 0.003] or list(withn.index[:1])
    names = [NAME[k].lower() for k in lead]
    lst = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    vals = ", ".join(spush(withn[k]) for k in lead)
    if np.sign(toy) != np.sign(total) and abs(toy) > 0.003:
        txt += (f" The season alone would push prices {'down' if toy < 0 else 'up'} {pct(toy)}, but {lst} push them "
                f"{'up' if up else 'down'} by more ({vals}).")
    else:
        txt += f" The main reasons: {lst} ({vals})."
        ag = [k for k in against.index[:1] if abs(against[k]) > 0.003]
        if ag:
            txt += f" {NAME[ag[0]]} pushes the other way ({spush(against[ag[0]])})."
    txt += f" Of all these effects, {gru_all:.0f}% come from the GRU and {100 - gru_all:.0f}% from the analyst's model."
    return txt


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/driver_view_20261123")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    P = pd.read_csv(d / "prod" / "pushes_long.csv", parse_dates=["origin"])
    P["driver"] = P.theme.replace(FOLD)
    K = P.groupby(["h", "market", "origin", "driver", "half"]).push.sum().unstack("half").fillna(0.0)
    J = K.Joint.unstack("driver")
    drift = J["Baseline drift"]
    J = J.reindex(columns=ORDER).fillna(0.0)
    GH = (0.5 * K.GRU.abs()).unstack("driver").reindex(columns=ORDER).fillna(0.0)
    AH = (0.5 * K.Analyst.abs()).unstack("driver").reindex(columns=ORDER).fillna(0.0)
    GS = (0.5 * K.GRU).unstack("driver").reindex(columns=ORDER).fillna(0.0)
    AS = (0.5 * K.Analyst).unstack("driver").reindex(columns=ORDER).fillna(0.0)
    runs = sorted(P.origin.unique())[-12:]
    have = J.reset_index().query("origin in @runs").groupby("market").origin.nunique()
    markets = sorted(have[have == len(runs)].index)
    pub = pd.read_csv(PUB, parse_dates=["origin"]).set_index(["h", "market"])
    latest = runs[-1]
    F = load_facts([pd.Timestamp(r) for r in runs], markets)
    g = run_model(load_inputs("data/analyst_inputs"), True)
    for r in runs:
        r = pd.Timestamp(r)
        nat = {"gapfree": float(g["GAP_FREE"].get(r, np.nan)), "nat_p": float(np.exp(g["NATW"].get(r, np.nan))),
               "ipp_par": float(np.exp(g["IPP0"].get(r, np.nan)))}
        for m in markets + [AVG]:
            F[(r, m)].update(nat)
    A = J.abs()
    usual_m, usual_all = A.groupby(["h", "market"]).mean(), A.groupby(["h"]).mean()
    out = {"drivers": [NAME[k] for k in ORDER], "markets": markets, "runs": [], "views": {}}
    for r in runs:
        r = pd.Timestamp(r)
        out["runs"].append({"origin": str(r.date()), "issued": mname(r + pd.DateOffset(months=1)), "prices": mname(r),
                            "published": bool(r == latest)})
    for h in (1, 3, 6):
        for r in runs:
            r = pd.Timestamp(r)
            rows = {}
            for m in markets + [AVG]:
                here = m != AVG
                where = m if here else f"these {len(markets)} markets"
                if not here:
                    sel = lambda T: T.xs((h, r), level=("h", "origin")).loc[markets]
                    X = sel(J)
                    x, absx, u = X.mean(), X.abs().mean(), usual_all.loc[h]
                    gh, ah, gs, as_ = sel(GH).mean(), sel(AH).mean(), sel(GS).mean(), sel(AS).mean()
                    total = float(np.mean([rows[mm]["total"] for mm in markets]))
                    p0 = float(np.mean([rows[mm]["p0"] for mm in markets]))
                    pf = float(np.mean([rows[mm]["pf"] for mm in markets]))
                    dr = total - float(x.sum())
                else:
                    x = J.loc[(h, m, r)]
                    absx, u = x.abs(), usual_m.loc[(h, m)]
                    gh, ah, gs, as_ = GH.loc[(h, m, r)], AH.loc[(h, m, r)], GS.loc[(h, m, r)], AS.loc[(h, m, r)]
                    p0 = F[(r, m)]["p0"]
                    if r == latest and (h, m) in pub.index:
                        q = pub.loc[(h, m)]
                        p0, pf = float(q.origin_price_gru), float(q.joint)
                        total = float(np.log(pf / p0))
                        dr = total - float(x.sum())
                    else:
                        dr = float(drift.loc[(h, m, r)])
                        total = float(x.sum() + dr)
                        pf = p0 * float(np.exp(total))
                share, ushare = 100 * absx / absx.sum(), 100 * u / u.sum()
                top = (share - ushare).idxmax()
                gru_all = 100 * gh.sum() / (gh.sum() + ah.sum())
                f = F[(r, m)]
                cards = {}
                for k in ORDER:
                    gp = 100 * gh[k] / (gh[k] + ah[k]) if gh[k] + ah[k] > 0 else 0.0
                    note = split_note(gp, gh[k], ah[k])
                    if not note and np.sign(gs[k]) != np.sign(as_[k]) and min(abs(gs[k]), abs(as_[k])) > 0.002:
                        note = (f"The two models disagree here: the GRU pushes {'up' if gs[k] > 0 else 'down'} "
                                f"{pct(gs[k])}, the analyst's model {'up' if as_[k] > 0 else 'down'} {pct(as_[k])}, so they partly cancel.")
                    cards[NAME[k]] = {"push": round(100 * float(x[k]), 3), "share": round(float(share[k]), 1),
                                      "usual": round(float(ushare[k]), 1), "gru_pct": round(float(gp), 0),
                                      "gru_eff": round(100 * float(gs[k]), 2), "an_eff": round(100 * float(as_[k]), 2),
                                      "split_note": note,
                                      "say": say(k, f, float(x[k]), r, h, where, here),
                                      "why": why(k, float(share[k]), float(ushare[k]),
                                                 float(absx[k] / u[k]) if u[k] > 0 else 1.0, top, f, float(x[k]), float(u[k]), r, h, here)}
                rows[m] = {"total": total, "p0": p0, "pf": pf, "drift": dr, "gru_all": round(float(gru_all), 0),
                           "headline": headline({k: float(x[k]) for k in ORDER}, total, p0, pf, r, h,
                                                m if here else f"the {len(markets)} markets (on average)", gru_all),
                           "cards": cards}
            out["views"][f"{h}|{r.date()}"] = {m: {**v, "total": round(100 * v["total"], 2), "drift": round(100 * v["drift"], 2),
                                                   "p0": round(v["p0"], 1), "pf": round(v["pf"], 1)} for m, v in rows.items()}
    js = json.dumps(out, separators=(",", ":"), allow_nan=False)
    html = (d / "template_v3.html").read_text().replace("__DATA__", js)
    Path(a.out).write_text(html)
    v = out["views"][f"1|{latest.date()}"]
    for m in ("Kano, Dawanau", AVG):
        print(m, "|", v[m]["headline"])
        for k, c in v[m]["cards"].items():
            print(f"  {k}: {c['share']}% (normally {c['usual']}) GRU {c['gru_pct']}% | {c['say']} | {c['why']} | {c['split_note']}")
    print(a.out, len(html))


if __name__ == "__main__":
    main()
