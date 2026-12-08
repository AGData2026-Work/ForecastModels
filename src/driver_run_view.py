"""
Driver view per forecast run (owner request, 2026-11-23): each monthly run gets its own driver weights, and each
driver's text says what that month's data showed and why the driver counts for more or less than usual.

    .venv/bin/python src/driver_run_view.py --dir outputs/driver_view_20261123 \
        --out outputs/driver_view_20261123/20261123_Augmentum_Dashboard_FEWSNET-JointForecastDrivers_v2.html

Pushes: outputs/driver_view_20261123/prod/pushes_long.csv, from src/driver_weights.py --weights 0.5,0.5,0.5 (the
production joint forecast, D-78: each model's predicted change counts half) with the GRU attribution rerun on panel v15
(outputs/gru_attribution_20261123). Runs = the last 12 origins (Nov 2025 to Oct 2026 prices; forecast issued the next
month). The latest run is the published forecast of 11 Nov 2026 (outputs/joint_forecast/predictions/2026-11-11.csv):
its forecast change is taken from that file and the gap to the sum of driver pushes (under 1 point; the GRU part is
attributed on the mean of 7 seeds, production takes the median) goes into "starting drift". Earlier runs are today's
models applied to those months, so their forecast is not what was issued then.
Weight of a driver in a run = |push| / sum of |push| over drivers (at a market), or mean |push| over markets / sum (all
markets). "Usual" = the same over every origin from Jan 2017 (that market, or all markets).
Context facts (per market and origin; all markets = mean over markets):
  prices, upstream price, rainfall, NDVI  data/panel_monthly_gapfilled_pit.parquet (panel v15)
  weekly quotes                           data/analyst_inputs/weekly_quotes.csv (White)
  naira rate, import parity               the production parity file (configs/build3_monthly_fxdaily_gapfilled_pit_parity.yaml)
  seasonal index                          outputs/seasonal_index_20261111/seasonal_index_by_market.csv (national as fallback)
  headline inflation, sorghum             data/analyst_inputs/macro_monthly.csv, sorghum_price_ngn_per_100kg.csv
"""
from __future__ import annotations

import argparse
import warnings
import json
from pathlib import Path

import numpy as np
import pandas as pd

FOLD = {"Diesel": "Other", "Inflation": "Other", "Substitute crops": "Other"}
ORDER = ["Time of year", "Recent price path", "Weekly in-month signals", "Year-earlier prices", "Exchange rate",
         "Import cost gap", "Producing-area prices", "Rainfall and crop greenness", "Other"]
MON = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
       "December"]
PARITY = "data/external/20261106_NADIH_ImportParity_Maize_Monthly_2006-01_2026-10_AugSepFobFRED_OctStandin_v1.csv"
PUB = "outputs/joint_forecast/predictions/2026-11-11.csv"
AVG = "__avg__"


def mname(ts) -> str:
    return f"{MON[ts.month - 1]} {ts.year}"


def pct(x, d=1) -> str:
    return f"{abs(100 * x):.{d}f}%"


def spush(x) -> str:
    v = round(100 * x, 1)
    return ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.1f}%"


def ngn(x) -> str:
    return f"₦{x:,.0f}/kg"


def load_facts(origins, markets):
    p = pd.read_parquet("data/panel_monthly_gapfilled_pit.parquet")
    p["date"] = pd.to_datetime(p.date)
    price = p.pivot(index="date", columns="market", values="price")
    up = p.pivot(index="date", columns="market", values="upstream_price")
    upm = p.groupby("market").upstream_market.first()
    rain = p.pivot(index="date", columns="market", values="rainfall_inverse_distance")
    ndvi = p.pivot(index="date", columns="market", values="ndvi_inverse_distance")
    par = pd.read_csv(PARITY)
    par["month"] = pd.to_datetime(par.month + "-01")
    par = par.set_index("month")
    wk = pd.read_csv("data/analyst_inputs/weekly_quotes.csv", parse_dates=["week_end"])
    wk = wk[wk.type == "White"]
    si = pd.read_csv("outputs/seasonal_index_20261111/seasonal_index_by_market.csv").set_index("market")
    nat = pd.read_csv("outputs/seasonal_index_20261111/seasonal_index.csv").set_index("month").normal_index
    macro = pd.read_csv("data/analyst_inputs/macro_monthly.csv", parse_dates=["month"]).set_index("month")
    sor = pd.read_csv("data/analyst_inputs/sorghum_price_ngn_per_100kg.csv", parse_dates=["month"]).set_index("month")
    ab = [m[:3] for m in MON]

    def sidx(m, month):
        return si.loc[m, ab[month - 1]] if m in si.index else nat[ab[month - 1]]

    def g(df, m, d):
        try:
            v = df.at[d, m]
            return float(v) if pd.notna(v) else np.nan
        except KeyError:
            return np.nan

    F = {}
    for o in origins:
        for m in markets:
            f = {"p0": g(price, m, o), "p1": g(price, m, o - pd.DateOffset(months=1)),
                 "p3": g(price, m, o - pd.DateOffset(months=3)), "p12": g(price, m, o - pd.DateOffset(months=12)),
                 "avg12": float(price.loc[o - pd.DateOffset(months=11):o, m].mean()),
                 "up_market": upm.get(m) if isinstance(upm.get(m), str) else None,
                 "up0": g(up, m, o), "up1": g(up, m, o - pd.DateOffset(months=1)), "up3": g(up, m, o - pd.DateOffset(months=3))}
            q = wk[(wk.market == m) & (wk.week_end.dt.to_period("M") == o.to_period("M"))].sort_values("week_end")
            f["wk_n"], f["wk_last"], f["wk_mean"] = len(q), (q.price_ngn_per_kg.iloc[-1] if len(q) else np.nan), (q.price_ngn_per_kg.mean() if len(q) else np.nan)
            for h in (1, 3, 6):
                t = o + pd.DateOffset(months=h)
                f[f"season{h}"] = sidx(m, t.month) / sidx(m, o.month) - 1
            f["season_prev"] = sidx(m, o.month) / sidx(m, (o - pd.DateOffset(months=1)).month) - 1
            # rainfall: the latest season (Apr-Oct) to date vs the same months in earlier years
            yr = o.year if o.month >= 4 else o.year - 1
            last = min(o, pd.Timestamp(f"{yr}-10-01"))
            mons = pd.date_range(f"{yr}-04-01", last, freq="MS")
            cur = rain.loc[rain.index.isin(mons), m].sum()
            hist = [rain.loc[rain.index.isin([d - pd.DateOffset(years=k) for d in mons]), m].sum() for k in range(1, 9)]
            hist = [x for x in hist if x > 0]
            f["rain_anom"] = cur / np.mean(hist) - 1 if hist and cur > 0 else np.nan
            f["rain_last"] = last
            nd_hist = [g(ndvi, m, o - pd.DateOffset(years=k)) for k in range(1, 9)]
            f["ndvi_anom"] = g(ndvi, m, o) / np.nanmean(nd_hist) - 1 if np.isfinite(np.nanmean(nd_hist)) else np.nan
            f["sor3"] = g(sor, m, o) / g(sor, m, o - pd.DateOffset(months=3)) - 1
            F[(o, m)] = f
        nf = {"fx0": par.at[o, "naira_per_usd"], "fx3": par.at[o - pd.DateOffset(months=3), "naira_per_usd"],
              "fx12": par.at[o - pd.DateOffset(months=12), "naira_per_usd"], "parity": par.at[o, "parity_ngn_per_kg"],
              "infl": macro.headline_mom.get(o - pd.DateOffset(months=1), np.nan)}
        for m in markets:
            F[(o, m)].update(nf)
        keys = [k for k, v in F[(o, markets[0])].items() if isinstance(v, (int, float, np.floating)) and k not in nf]
        a = {k: float(np.nanmean([F[(o, m)][k] for m in markets])) for k in keys}
        a.update(nf, up_market=None, rain_last=F[(o, markets[0])]["rain_last"])
        a["wk_n"] = int(np.sum([F[(o, m)]["wk_n"] > 0 for m in markets]))
        a["wk_gap"] = float(np.nanmean([F[(o, m)]["wk_last"] / F[(o, m)]["wk_mean"] - 1 for m in markets if F[(o, m)]["wk_n"] >= 2]))
        a["up_chg"] = float(np.nanmean([F[(o, m)]["up0"] / F[(o, m)]["up1"] - 1 for m in markets]))
        F[(o, AVG)] = a
    return F


def say(d, f, push, o, h, where) -> str:
    O, T = mname(o), mname(o + pd.DateOffset(months=h))
    Om = MON[o.month - 1]
    Ofrom = Om if o.year == (o + pd.DateOffset(months=h)).year else O
    eff = "adds price pressure" if push > 0.0005 else "eases price pressure" if push < -0.0005 else "barely moves the forecast"
    tail = f" Effect on this forecast: {spush(push)}, {eff}."
    if d == "Time of year":
        s = f["season%d" % h]
        tm = (o + pd.DateOffset(months=h)).month
        why = (" as the main harvest reaches markets" if s < 0 and tm in (9, 10, 11, 12) else
               " as stocks from the last harvest run down" if s > 0 and tm in (1, 2, 3, 4, 5, 6, 7, 8) else "")
        if abs(s) < 0.01:
            txt = f"Prices at {where} usually change little between {Ofrom} and {T}."
        else:
            txt = f"Between {Ofrom} and {T}, prices at {where} usually {'fall' if s < 0 else 'rise'} about {pct(s)}{why}."
        if abs(push) > 0.003 and (abs(s) < 0.01 or np.sign(push) != np.sign(s)):
            txt += f" The models' own seasonal reading for these months still points {'down' if push < 0 else 'up'}."
        if abs(f["season_prev"]) > 0.03 and np.isfinite(f["p1"]) and np.isfinite(f["p0"]):
            act = f["p0"] / f["p1"] - 1
            if np.sign(act) != np.sign(f["season_prev"]):
                txt += f" {Om} itself went against the season: prices usually {'fall' if f['season_prev'] < 0 else 'rise'} about {pct(f['season_prev'], 0)} that month but {'rose' if act > 0 else 'fell'} {pct(act)}."
        return txt + tail
    if d == "Recent price path":
        c3 = f["p0"] / f["p3"] - 1
        lv = f["p0"] / f["avg12"] - 1
        txt = (f"Prices {'rose' if c3 > 0 else 'fell'} {pct(c3)} over the past three months, to {ngn(f['p0'])} in {Om}, "
               f"and sit {pct(lv)} {'above' if lv > 0 else 'below'} their 12-month average.")
        if abs(push) > 0.002:
            txt += (" The models read this as momentum that carries on." if np.sign(push) == np.sign(c3)
                    else " The models read this as a move that tends to ease back.")
        return txt + tail
    if d == "Weekly in-month signals":
        if where.startswith("the "):
            if not np.isfinite(f.get("wk_gap", np.nan)):
                return f"Few weekly quotes were published for {Om}, so this driver says little this month." + tail
            gp = f["wk_gap"]
            return (f"Across the markets, {Om}'s last weekly quote was on average {pct(gp)} {'above' if gp > 0 else 'below'} the month's "
                    f"average: prices left {Om} {'rising' if gp > 0 else 'falling'}." + tail)
        if f["wk_n"] < 2:
            return f"{where} had {'one weekly quote' if f['wk_n'] == 1 else 'no weekly quotes'} in {Om}, so this driver says little this month." + tail
        gp = f["wk_last"] / f["wk_mean"] - 1
        return (f"The last {Om} quote was {ngn(f['wk_last'])}, {pct(gp)} {'above' if gp > 0 else 'below'} the month's average of "
                f"{ngn(f['wk_mean'])}: prices left {Om} {'rising' if gp > 0 else 'falling'}." + tail)
    if d == "Year-earlier prices":
        c = f["p0"] / f["p12"] - 1
        return (f"A year earlier, in {mname(o - pd.DateOffset(months=12))}, the price was {ngn(f['p12'])}; today's is "
                f"{pct(c)} {'higher' if c > 0 else 'lower'}." + tail)
    if d == "Exchange rate":
        c3, c12 = f["fx0"] / f["fx3"] - 1, f["fx0"] / f["fx12"] - 1
        w3 = "weaker" if c3 > 0 else "stronger"
        w12 = "weaker" if c12 > 0 else "stronger"
        return (f"The naira averaged ₦{f['fx0']:,.0f} per US dollar in {Om}: {pct(c3)} {w3} than three months earlier and "
                f"{pct(c12)} {w12} than a year earlier. A {'stronger' if c12 < 0 else 'weaker'} naira makes imported grain and "
                f"inputs {'cheaper' if c12 < 0 else 'dearer'}."
                + (f" The models still read the exchange rate as {'adding to' if push > 0 else 'easing'} price pressure in this forecast."
                   if abs(push) > 0.003 and np.sign(push) != np.sign(c12) else "") + tail)
    if d == "Import cost gap":
        gp = f["p0"] / f["parity"] - 1
        return (f"Maize imported from the world market would land at about {ngn(f['parity'])}; local maize at {ngn(f['p0'])} is "
                f"{pct(gp)} {'above' if gp > 0 else 'below'} that, "
                + ("so imports cap how far prices can climb." if gp > 0 else "so local prices have room to rise toward import cost.")
                + (f" The models still read import costs as {'supporting' if push > 0 else 'holding down'} prices in this forecast."
                   if abs(push) > 0.003 and np.sign(push) == np.sign(gp) else "")
                + tail)
    if d == "Producing-area prices":
        if where.startswith("the "):
            c = f["up_chg"]
            return f"Prices in the supplying markets {'rose' if c > 0 else 'fell'} {pct(c)} on average in {Om}; moves there usually reach consumer markets within weeks." + tail
        if not f["up_market"] or not np.isfinite(f["up0"]):
            return f"{where} is itself a producing area with no tracked supplying market, so this driver plays no part." + tail
        c1 = f["up0"] / f["up1"] - 1
        c3 = f["up0"] / f["up3"] - 1
        return (f"In {f['up_market']}, the market that supplies {where}, prices {'rose' if c1 > 0 else 'fell'} {pct(c1)} in {Om} "
                f"to {ngn(f['up0'])} ({'up' if c3 > 0 else 'down'} {pct(c3)} over three months)." + tail)
    if d == "Rainfall and crop greenness":
        r, n = f["rain_anom"], f["ndvi_anom"]
        last = f["rain_last"]
        parts = []
        if np.isfinite(r):
            parts.append(f"rainfall from April to {MON[last.month - 1]} {last.year} was {pct(r)} {'above' if r > 0 else 'below'} the usual")
        if np.isfinite(n):
            parts.append(f"crops in {Om} looked {'greener' if n > 0 else 'less green'} than usual from satellite ({'+' if n > 0 else '−'}{pct(n)})")
        return ("This season, " + " and ".join(parts) + "." if parts else "No recent rainfall data.") + tail
    if d == "Other":
        parts = []
        if np.isfinite(f["infl"]):
            parts.append(f"headline inflation was {f['infl']:.2f}% month on month in {MON[(o - pd.DateOffset(months=1)).month - 1]}")
        if np.isfinite(f.get("sor3", np.nan)):
            parts.append(f"sorghum, a substitute grain, " + ("was flat over three months" if abs(f['sor3']) < 0.002 else f"{'rose' if f['sor3'] > 0 else 'fell'} {pct(f['sor3'])} over three months"))
        return ("Diesel, inflation and sorghum together: " + "; ".join(parts) + "." if parts else "Diesel, inflation and sorghum together.") + tail
    return tail


def reason(d, f, push, typ, strong, o, h) -> str:
    """A fact-checked reason; falls back to the size of the push when the data do not explain it."""
    Om = MON[o.month - 1]
    g = lambda a, b: a / b - 1 if np.isfinite(a) and np.isfinite(b) and b else np.nan
    if d == "Time of year":
        sv = abs(f["season%d" % h])
        if strong and sv >= 0.04: return "a sizeable seasonal move is usually due over these months"
        if not strong and sv < 0.02: return "little seasonal movement is usually due over these months"
    if d == "Recent price path":
        c3 = g(f["p0"], f["p3"])
        if strong and abs(c3) > 0.08: return f"prices moved {pct(c3)} in three months"
        if not strong and abs(c3) < 0.04: return "prices have been fairly steady"
        if not strong and abs(c3) > 0.08: return "the models read the recent move partly as momentum and partly as a level that tends to ease back, and the two largely cancel"
    if d == "Weekly in-month signals":
        gp = f.get("wk_gap", np.nan) if "wk_gap" in f else (g(f["wk_last"], f["wk_mean"]) if f["wk_n"] >= 2 else np.nan)
        if not strong and f.get("wk_n", 0) < 2 and "wk_gap" not in f: return f"few weekly quotes were published for {Om}"
        if strong and abs(gp) > 0.03: return f"prices moved {pct(gp)} away from the monthly average by the end of {Om}"
        if not strong and abs(gp) < 0.015: return f"prices were flat inside {Om}"
    if d == "Year-earlier prices":
        c = g(f["p0"], f["p12"])
        if strong and abs(c) > 0.15: return f"today's price is {pct(c, 0)} {'above' if c > 0 else 'below'} last year's"
        if not strong and abs(c) < 0.08: return "today's price is close to last year's"
    if d == "Exchange rate":
        c3, c12 = g(f["fx0"], f["fx3"]), g(f["fx0"], f["fx12"])
        if strong and (abs(c3) > 0.05 or abs(c12) > 0.15): return f"the naira has moved {pct(c3)} in three months and {pct(c12)} in a year"
        if not strong and abs(c3) < 0.03: return "the naira has been fairly steady over the past three months"
    if d == "Import cost gap":
        gp = g(f["p0"], f["parity"])
        if strong and abs(gp) > 0.15: return f"local maize sits {pct(gp, 0)} {'above' if gp > 0 else 'below'} import cost"
        if not strong and abs(gp) < 0.10: return f"local maize is within {pct(gp, 0)} of import cost"
    if d == "Producing-area prices":
        c = f["up_chg"] if "up_chg" in f else g(f["up0"], f["up1"])
        if not strong and not f.get("up_market") and "up_chg" not in f: return "this market has no tracked supplying market"
        if strong and abs(c) > 0.05: return f"prices in the supplying market{'s' if 'up_chg' in f else ''} moved {pct(c)} in {Om}"
        if not strong and abs(c) < 0.03: return f"prices in the supplying market{'s' if 'up_chg' in f else ''} were steady in {Om}"
    if d == "Rainfall and crop greenness":
        r, n = f["rain_anom"], f["ndvi_anom"]
        if strong and (abs(r) > 0.15 or abs(n) > 0.05): return "the season is well away from normal"
        if not strong and abs(r) < 0.10 and abs(n) < 0.05: return "the season is close to normal"
    if d == "Other" and not strong:
        return "these smaller inputs were quiet"
    return (f"its push ({spush(push)}) is {abs(push) / typ:.1f} times its typical size ({100 * typ:.1f}%)" if strong
            else f"its push ({spush(push)}) is well under its typical size ({100 * typ:.1f}%)")


def fmt_share(v) -> str:
    return f"{v:.1f}%" if v < 2 else f"{v:.0f}%"


def why(d, share, usual, ratio, top, f, push, typ, o, h) -> str:
    u = f"{fmt_share(share)} of this forecast's moves, against {fmt_share(usual)} usually"
    if ratio >= 1.4:
        return f"Counts for more than usual ({u}): {reason(d, f, push, typ, True, o, h)}."
    if ratio <= 0.6:
        return f"Counts for less than usual ({u}): {reason(d, f, push, typ, False, o, h)}."
    if usual > 0 and share / usual >= 1.3:
        return f"Counts for more than usual ({u}), mainly because other drivers are quieter this month; its own push is about normal."
    if usual > 0 and share / usual <= 0.75:
        return f"Counts for less than usual ({u}), mainly because the {top.lower()} driver counts for far more than usual this month; its own push is about normal."
    return f"Close to its usual weight ({u})."


def headline(pushes, drift, total, p0, pf, o, h, where) -> str:
    T = mname(o + pd.DateOffset(months=h))
    up = total > 0
    txt = f"This forecast sees the price at {where} {'rising' if up else 'falling'} {pct(np.expm1(total))} from {ngn(p0)} to about {ngn(pf)} in {T}."
    s = pd.Series(pushes)
    toy = s["Time of year"]
    withn = s[np.sign(s) == np.sign(total)].sort_values(key=abs, ascending=False)
    against = s[np.sign(s) != np.sign(total)].sort_values(key=abs, ascending=False)
    if np.sign(toy) != np.sign(total) and abs(toy) > 0.003:
        txt += f" Time of year alone would {'pull it down' if toy < 0 else 'push it up'} {pct(toy)}, but"
        lead = [k for k in withn.index[:3] if abs(withn[k]) >= 0.003] or list(withn.index[:1])
        txt += f" {', '.join(k.lower() for k in lead[:-1])}{' and ' if len(lead) > 1 else ''}{lead[-1].lower()} {'push it up' if up else 'pull it down'} harder ({', '.join(spush(withn[k]) for k in lead)})."
    else:
        lead = [k for k in withn.index[:2] if abs(withn[k]) >= 0.003] or list(withn.index[:1])
        if lead:
            txt += f" The main forces {'pushing it up' if up else 'pulling it down'} are {' and '.join(k.lower() for k in lead)} ({', '.join(spush(withn[k]) for k in lead)})"
            ag = [k for k in against.index[:1] if abs(against[k]) > 0.003]
            txt += (f"; {ag[0].lower()} pulls the other way ({spush(against[ag[0]])})." if ag else ".")
    if abs(drift) > 0.003:
        txt += f" The models' usual drift adds {spush(drift)}."
    return txt


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/driver_view_20261123")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    P = pd.read_csv(d / "prod" / "pushes_long.csv", parse_dates=["origin"])
    P = P[P.half == "Joint"].copy()
    P["driver"] = P.theme.replace(FOLD)
    J = P.groupby(["h", "market", "origin", "driver"]).push.sum().unstack("driver")
    drift = J["Baseline drift"]
    J = J.reindex(columns=ORDER).fillna(0.0)
    runs = sorted(P.origin.unique())[-12:]
    have = J.reset_index().query("origin in @runs").groupby("market").origin.nunique()
    markets = sorted(have[have == len(runs)].index)
    pub = pd.read_csv(PUB, parse_dates=["origin"]).set_index(["h", "market"])
    latest = runs[-1]
    F = load_facts([pd.Timestamp(r) for r in runs], markets)
    # usual |push| per driver: per market and over all markets, every origin
    A = J.abs()
    usual_m = A.groupby(["h", "market"]).mean()
    usual_all = A.groupby(["h"]).mean()
    out = {"drivers": ORDER, "markets": markets, "runs": [], "latest": str(latest.date()),
           "usual_share": {}, "views": {}}
    for h in (1, 3, 6):
        u = usual_all.loc[h]
        out["usual_share"][str(h)] = (100 * u / u.sum()).round(1).tolist()
    for r in runs:
        r = pd.Timestamp(r)
        out["runs"].append({"origin": str(r.date()), "issued": mname(r + pd.DateOffset(months=1)), "prices": mname(r),
                            "published": bool(r == latest)})
    for h in (1, 3, 6):
        for r in runs:
            r = pd.Timestamp(r)
            rows = {}
            for m in markets + [AVG]:
                where = f"the {len(markets)} markets on average" if m == AVG else m
                if m == AVG:
                    X = J.xs((h, r), level=("h", "origin")).loc[markets]
                    x, absx = X.mean(), X.abs().mean()
                    u = usual_all.loc[h]
                    tot_m = []
                    for mm in markets:
                        tot_m.append(rows[mm]["total"])
                    total = float(np.mean(tot_m))
                    p0 = float(np.mean([rows[mm]["p0"] for mm in markets]))
                    pf = float(np.mean([rows[mm]["pf"] for mm in markets]))
                    dr = total - float(x.sum())
                else:
                    x = J.loc[(h, m, r)]
                    absx = x.abs()
                    u = usual_m.loc[(h, m)]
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
                share = 100 * absx / absx.sum()
                ushare = 100 * u / u.sum()
                top = (share - 100 * u / u.sum()).idxmax()
                f = F[(r, m)]
                cards = {}
                for dname in ORDER:
                    cards[dname] = {"push": round(100 * float(x[dname]), 3), "share": round(float(share[dname]), 1),
                                    "usual": round(float(ushare[dname]), 1),
                                    "say": say(dname, f, float(x[dname]), r, h, where),
                                    "why": why(dname, float(share[dname]), float(ushare[dname]),
                                               float(absx[dname] / u[dname]) if u[dname] > 0 else 1.0, top,
                                               f, float(x[dname]), float(u[dname]), r, h)}
                rows[m] = {"total": total, "p0": p0, "pf": pf, "drift": dr,
                           "headline": headline({k: float(x[k]) for k in ORDER}, dr, total, p0, pf, r, h, where),
                           "cards": cards}
            out["views"][f"{h}|{r.date()}"] = {m: {**v, "total": round(100 * v["total"], 2), "drift": round(100 * v["drift"], 2),
                                                   "p0": round(v["p0"], 1), "pf": round(v["pf"], 1)} for m, v in rows.items()}
    js = json.dumps(out, separators=(",", ":"), allow_nan=False)
    (d / "run_view_data.json").write_text(js)
    html = (d / "template_v2.html").read_text().replace("__DATA__", js)
    Path(a.out).write_text(html)
    v = out["views"][f"1|{latest.date()}"]
    for m in ("Kano, Dawanau", AVG):
        print(m, "|", v[m]["headline"])
        for k in ORDER:
            c = v[m]["cards"][k]
            print(f"  {k}: {c['share']}% (usual {c['usual']}) | {c['say']} | {c['why']}")
    print(a.out, len(html))


if __name__ == "__main__":
    main()
