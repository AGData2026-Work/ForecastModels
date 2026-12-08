"""
Experiments with the new FEWS NET weekly pull and the AFEX weekly and daily series (owner request, 2026-11-13: "as many
experiments as you can ... compare with the AFEX panel ... insights from the weekly AFEX series").

    .venv/bin/python src/weekly_afex_experiments.py --out outputs/weekly_afex_20261113 [--only e1 e4 ...]

Inputs
  FEWS NET weekly   data/external/fewsnet_full_20261111/20261111_FEWSNET_API_Nigeria_Maize_Weekly_Long_v1.csv
                    (owner's full pull, 11 Nov 2026; white wholesale used unless stated; NGN/kg)
  FEWS NET monthly  ..._Monthly_Long_v1.csv (same pull)
  AFEX weekly       ~/Downloads/20261111_AFEX_Maize_Observed_AllMarkets_v4.xlsx, sheet Weekly_Panel (observed only)
  AFEX daily        ~/Downloads/20261112_AFEX_API_Maize_HistoricalPrices_v1.xlsx (AFEX market data API, MAZ; what
                    the price is and its unit are not yet confirmed by AFEX; internal use only)
  old weekly panel  data/panel_weekly.parquet (what the D-68 weekly GRU was trained on)

Experiments (each writes its own CSVs, prefixed with its id)
  e1  audit: new weekly vs the old training panel; monthly value vs mean of the month's weeks; weekly coverage by month
  e2  AFEX vs FEWS NET at shared markets: level ratio, agreement of 4-week and monthly changes, lead-lag of weekly
      changes (cross-correlation, AFEX shifted -8..+8 weeks)
  e3  nowcasting FEWS NET's unpublished month from AFEX (the release-lag problem): FEWS NET month m from
        naive      FEWS NET m-1
        afex_pair  FEWS NET m-1 x AFEX change m-1 -> m at the paired market
        afex_all   FEWS NET m-1 x median AFEX change m-1 -> m over all AFEX markets reporting both months
        api        FEWS NET m-1 x AFEX API daily index change (monthly means)
      scored on every market-month where the method has inputs, and on common pairs
  e4  AFEX weekly insights: seasonal shape (weekly, 2021-2026), harvest dip timing by year, spread across markets,
      which AFEX markets lead the others, the latest weeks (Oct-Nov 2026)
  e5  weekly benchmarks at the protocol horizons (4, 13, 26 weeks) on the FEWS NET weekly series: naive, drift,
      momentum and a point-in-time seasonal naive, by period
  e6  the old weekly GRU (D-68) and its out-of-sample runs (D-70 to D-73): rescored against the weekly FEWS NET price of
      the target week where FEWS NET published one, and whether AFEX momentum at the origin explains its errors
  e7  the old weekly production GRU (D-68 backtest, 2015-2024) against naive and the point-in-time seasonal benchmark
  e8  the production joint forecast (monthly backtest) against naive and a monthly point-in-time seasonal benchmark
  e9  momentum / mean reversion (AFEX, FEWS NET weekly), retail and yellow as leading signals for white wholesale,
      AFEX API lead-lag against FEWS NET, weekly noise
  e10 the month's last weekly quote against the monthly mean as a do-nothing forecast
  e11 the production joint forecast adjusted by the last week's distance from the monthly mean (weight fitted on
      earlier targets only), and what it would do to the published 11 Nov forecast (illustration, not adopted)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FW = "data/external/fewsnet_full_20261111/20261111_FEWSNET_API_Nigeria_Maize_Weekly_Long_v1.csv"
FM = "data/external/fewsnet_full_20261111/20261111_FEWSNET_API_Nigeria_Maize_Monthly_Long_v1.csv"
AW = str(Path.home() / "Downloads/20261111_AFEX_Maize_Observed_AllMarkets_v4.xlsx")
AD = str(Path.home() / "Downloads/20261112_AFEX_API_Maize_HistoricalPrices_v1.xlsx")
CONTINUED = ["Biu", "Damaturu", "Dandume", "Ibadan, Bodija", "Kano, Dawanau", "Kaura Namoda", "Maiduguri", "Mubi", "Potiskum"]
# FEWS NET market -> AFEX market: same market, or the stand-in the gap-filled panel uses (src/build_gapfilled_panel.py PLAN)
PAIRS = {"Dandume": ("Dandume", "same market"), "Kano, Dawanau": ("Dawanau", "same market"),
         "Saminaka": ("Saminaka", "same market"), "Giwa": ("Giwa", "same market"),
         "Kaura Namoda": ("Talata Mafara", "stand-in, Zamfara"), "Gombe": ("Billiri", "stand-in, Gombe")}


def fews_weekly(series: str = "white_wholesale") -> pd.DataFrame:
    w = pd.read_csv(FW, parse_dates=["period_date"])
    w = w[w.series == series][["market", "period_date", "ngn_per_kg"]]
    return w.rename(columns={"period_date": "date", "ngn_per_kg": "price"})


def fews_monthly(series: str = "white_wholesale") -> pd.DataFrame:
    m = pd.read_csv(FM, parse_dates=["period_date"])
    m = m[m.series == series]
    return pd.DataFrame({"market": m.market, "month": m.period_date.dt.to_period("M"), "price": m.ngn_per_kg})


def afex_weekly() -> pd.DataFrame:
    a = pd.read_excel(AW, "Weekly_Panel")
    a = a[a.price_NGN_per_kg.notna()][["market", "date", "price_NGN_per_kg"]].rename(columns={"price_NGN_per_kg": "price"})
    a["date"] = pd.to_datetime(a.date)
    return a


def afex_daily() -> pd.DataFrame:
    d = pd.read_excel(AD, "Prices")
    d = pd.DataFrame({"date": pd.to_datetime(d.date), "price": pd.to_numeric(d.price, errors="coerce")}).dropna()
    return d.sort_values("date")


def mlog(s: pd.Series) -> pd.Series:
    return np.log(s)


# ---------------------------------------------------------------- e1
def e1(out: Path, log: dict) -> None:
    w = fews_weekly()
    o = pd.read_parquet("data/panel_weekly.parquet")[["market", "date", "price", "is_proxy_price"]]
    m = o.merge(w.rename(columns={"price": "new"}), on=["market", "date"], how="outer", indicator=True)
    b = m[m._merge == "both"]
    log["e1"] = {"old_panel_rows_with_price": int(o.price.notna().sum()), "matched_rows": int(len(b)),
                 "matched_equal_within_0.01": int(((b.new - b.price).abs() < 0.01).sum()),
                 "old_panel_prices_not_in_pull": int(((m._merge == "left_only") & m.price.notna()).sum()),
                 "of_which_proxy": int(((m._merge == "left_only") & m.price.notna() & m.is_proxy_price).sum()),
                 "pull_rows_not_in_old_panel": int((m._merge == "right_only").sum())}
    mo = fews_monthly()
    wk = w.assign(month=w.date.dt.to_period("M")).groupby(["market", "month"]).price.agg(["mean", "count", "last", "first"]).reset_index()
    x = mo.merge(wk, on=["market", "month"])
    log["e1"]["monthly_equals_mean_of_weeks_share"] = float(((x["mean"] / x.price - 1).abs() < 1e-4).mean())
    log["e1"]["monthly_vs_last_week_median_abs_pct"] = float(100 * (x["last"] / x.price - 1).abs().median())
    cov = w[w.date >= "2024-09-01"].assign(month=lambda d: d.date.dt.to_period("M").astype(str)).pivot_table(
        index="month", columns="market", values="price", aggfunc="count").fillna(0).astype(int)
    cov.to_csv(out / "e1_weekly_quotes_per_month_2024-09_on.csv")
    # within-month spread of the weekly quotes: how much a single week can differ from the month
    w2 = w.assign(month=w.date.dt.to_period("M")).merge(mo, on=["market", "month"], suffixes=("", "_m"))
    w2["dev_pct"] = 100 * (w2.price / w2.price_m - 1)
    s = w2.groupby(w2.date.dt.year).dev_pct.agg(n="size", median_abs=lambda v: v.abs().median(),
                                                  p90_abs=lambda v: v.abs().quantile(.9)).round(2)
    s.to_csv(out / "e1_week_vs_month_deviation_by_year.csv")


# ---------------------------------------------------------------- e2
def e2(out: Path, log: dict) -> None:
    f, a = fews_weekly(), afex_weekly()
    rows, lag_rows = [], []
    for fm, (am, kind) in PAIRS.items():
        x = f[f.market == fm].merge(a[a.market == am], on="date", suffixes=("_f", "_a"))
        if len(x) < 8:
            rows.append({"fews_market": fm, "afex_market": am, "kind": kind, "common_weeks": len(x)})
            continue
        x = x.sort_values("date")
        ratio = x.price_a / x.price_f
        # weekly grid for change correlations
        g = pd.DataFrame(index=pd.date_range(x.date.min(), x.date.max(), freq="7D"))
        g["f"] = np.log(f[f.market == fm].set_index("date").price).reindex(g.index)
        g["a"] = np.log(a[a.market == am].set_index("date").price).reindex(g.index)
        c4 = (g.f - g.f.shift(4)).corr(g.a - g.a.shift(4))
        mf = f[f.market == fm].assign(m=lambda d: d.date.dt.to_period("M")).groupby("m").price.mean()
        ma = a[a.market == am].assign(m=lambda d: d.date.dt.to_period("M")).groupby("m").price.mean()
        mm = pd.concat([mf.rename("f"), ma.rename("a")], axis=1).dropna()
        mm = mm.reindex(pd.period_range(mm.index.min(), mm.index.max(), freq="M"))
        cm = np.log(mm.f).diff().corr(np.log(mm.a).diff())
        dirm = ((np.log(mm.f).diff() > 0) == (np.log(mm.a).diff() > 0))[np.log(mm.f).diff().notna() & np.log(mm.a).diff().notna()]
        rows.append({"fews_market": fm, "afex_market": am, "kind": kind, "common_weeks": len(x),
                     "first": x.date.min().date(), "last": x.date.max().date(),
                     "median_ratio_afex_over_fews": ratio.median(), "ratio_p10": ratio.quantile(.1), "ratio_p90": ratio.quantile(.9),
                     "corr_4week_changes": c4, "corr_monthly_changes": cm, "monthly_pairs": int(dirm.size),
                     "same_direction_monthly_pct": 100 * dirm.mean() if dirm.size else np.nan})
        for k in range(-8, 9):   # k > 0: AFEX k weeks earlier lines up with FEWS NET now (AFEX leads)
            r = (g.f - g.f.shift(4)).corr((g.a - g.a.shift(4)).shift(k))
            n = int(((g.f - g.f.shift(4)).notna() & (g.a - g.a.shift(4)).shift(k).notna()).sum())
            lag_rows.append({"fews_market": fm, "afex_market": am, "afex_shift_weeks": k, "corr_4week_changes": r, "n": n})
    pd.DataFrame(rows).round(3).to_csv(out / "e2_pairs.csv", index=False)
    L = pd.DataFrame(lag_rows)
    L.round(3).to_csv(out / "e2_leadlag.csv", index=False)
    best = L[L.n >= 20].sort_values("corr_4week_changes", ascending=False).groupby("fews_market").head(1)
    best.round(3).to_csv(out / "e2_leadlag_best.csv", index=False)
    # AFEX API daily vs FEWS NET average of continuing markets, monthly
    d = afex_daily().assign(m=lambda x: x.date.dt.to_period("M")).groupby("m").price.mean().rename("api")
    mo = fews_monthly()
    fa = mo[mo.market.isin(CONTINUED)].groupby("month").price.median().rename("fews_median9")
    z = pd.concat([d, fa], axis=1).dropna()
    z["ratio"] = z.api / z.fews_median9
    z.round(2).to_csv(out / "e2_api_vs_fews_monthly.csv")
    full = pd.concat([d, fa], axis=1).reindex(pd.period_range(z.index.min(), z.index.max(), freq="M"))
    log["e2"] = {"api_months_overlap": int(len(z)),
                 "api_vs_fews_corr_monthly_changes": float(np.log(full.api).diff().corr(np.log(full.fews_median9).diff())),
                 "api_vs_fews_corr_levels": float(z.api.corr(z.fews_median9)),
                 "api_median_ratio": float(z.ratio.median())}


# ---------------------------------------------------------------- e3
def e3(out: Path, log: dict) -> None:
    mo = fews_monthly()
    a = afex_weekly().assign(month=lambda d: d.date.dt.to_period("M"))
    am = a.groupby(["market", "month"]).price.mean().unstack("market")                 # AFEX monthly means
    lam = np.log(am)
    ch_all = (lam - lam.shift(1)).median(axis=1, skipna=True)                         # median AFEX change m-1 -> m
    n_all = ((lam - lam.shift(1)).notna()).sum(axis=1)
    api = afex_daily().assign(month=lambda x: x.date.dt.to_period("M")).groupby("month").price.mean()
    ch_api = np.log(api).diff()
    rows = []
    fm = mo.pivot(index="month", columns="market", values="price")
    fm = fm.reindex(pd.period_range(fm.index.min(), fm.index.max(), freq="M"))
    for mk in fm.columns:
        s = fm[mk]
        for m in s.index[1:]:
            prev, act = s.get(m - 1), s.get(m)
            if pd.isna(prev) or pd.isna(act) or m < pd.Period("2021-05", "M"):
                continue
            r = {"market": mk, "month": str(m), "actual": act, "naive": prev}
            if mk in PAIRS and PAIRS[mk][0] in lam.columns:
                c = lam[PAIRS[mk][0]].get(m, np.nan) - lam[PAIRS[mk][0]].get(m - 1, np.nan)
                r["afex_pair"] = prev * np.exp(c) if pd.notna(c) else np.nan
            if pd.notna(ch_all.get(m, np.nan)) and n_all.get(m, 0) >= 3:
                r["afex_all"] = prev * np.exp(ch_all[m])
                r["afex_all_markets"] = int(n_all[m])
            if pd.notna(ch_api.get(m, np.nan)):
                r["api"] = prev * np.exp(ch_api[m])
            rows.append(r)
    X = pd.DataFrame(rows)
    X.round(2).to_csv(out / "e3_nowcast_rows.csv", index=False)
    S = []
    def score(q, label):
        for c in ["naive", "afex_pair", "afex_all", "api"]:
            if c not in q or q[c].notna().sum() == 0:
                continue
            v = q[q[c].notna()]
            S.append({"set": label, "method": c, "n": len(v),
                      "MAPE": 100 * ((v[c] - v.actual).abs() / v.actual).mean(),
                      "naive_MAPE_same_rows": 100 * ((v.naive - v.actual).abs() / v.actual).mean(),
                      "MAE": (v[c] - v.actual).abs().mean(),
                      "direction_right_pct": 100 * ((v[c] > v.naive) == (v.actual > v.naive))[v.actual != v.naive].mean()})
    score(X, "all rows each method has")
    for c in ["afex_pair", "afex_all", "api"]:
        if c in X:
            score(X[X[c].notna()][["actual", "naive", c]], f"rows with {c}")
    for per, q in [("2021-05 to 2024-09", X[X.month <= "2024-09"]), ("2024-10 to 2026-10", X[X.month >= "2024-10"])]:
        score(q, per)
    pd.DataFrame(S).round(2).to_csv(out / "e3_nowcast_scores.csv", index=False)
    # the latest months: what each method says for Nov 2026 (FEWS NET not out yet)
    last = fm.index.max()
    nxt = last + 1
    late = []
    for mk in CONTINUED + ["Giwa", "Saminaka"]:
        p0 = fm[mk].get(last, np.nan) if mk in fm else np.nan
        r = {"market": mk, "fews_last_month": str(last), "fews_last": p0}
        if mk in PAIRS and PAIRS[mk][0] in lam.columns:
            c = lam[PAIRS[mk][0]].get(nxt, np.nan) - lam[PAIRS[mk][0]].get(last, np.nan)
            r["afex_pair_change_pct"] = 100 * np.expm1(c) if pd.notna(c) else np.nan
        r["afex_all_change_pct"] = 100 * np.expm1(ch_all.get(nxt, np.nan))
        r["afex_all_markets"] = int(n_all.get(nxt, 0))
        r["api_change_pct"] = 100 * np.expm1(ch_api.get(nxt, np.nan))
        late.append(r)
    pd.DataFrame(late).round(2).to_csv(out / "e3_november_2026_signals.csv", index=False)


# ---------------------------------------------------------------- e4
def e4(out: Path, log: dict) -> None:
    a = afex_weekly()
    a["lp"] = np.log(a.price)
    # seasonal shape: deviation from each market's own 52-week centred mean, by week of year, pooled
    parts = []
    for mk, g in a.groupby("market"):
        g = g.set_index("date").reindex(pd.date_range(g.date.min(), g.date.max(), freq="7D"))
        ma = g.lp.rolling(52, center=True, min_periods=30).mean()
        parts.append(pd.DataFrame({"market": mk, "date": g.index, "dev": g.lp - ma}).dropna())
    D = pd.concat(parts)
    D["month"] = D.date.dt.month
    sm = D.groupby("month").dev.agg(n="size", mean="mean").assign(index=lambda s: 100 * np.exp(s["mean"] - s["mean"].mean()))
    f = fews_weekly()
    f["lp"] = np.log(f.price)
    fp = []
    for mk, g in f[f.date >= "2015-01-01"].groupby("market"):
        g = g.set_index("date").reindex(pd.date_range(g.date.min(), g.date.max(), freq="7D"))
        ma = g.lp.rolling(52, center=True, min_periods=30).mean()
        fp.append(pd.DataFrame({"date": g.index, "dev": g.lp - ma}).dropna())
    F = pd.concat(fp)
    fs = F.groupby(F.date.dt.month).dev.mean()
    sm["fews_index_same_method_2015_on"] = 100 * np.exp(fs - fs.mean()).values
    sm.round(2).to_csv(out / "e4_seasonal_afex_vs_fews.csv")
    # harvest timing: per year, the week of the AFEX weekly median peak (Jun-Sep) and of the trough (Sep-Dec)
    med = a.groupby("date").lp.median()
    cnt = a.groupby("date").lp.size()
    med = med[cnt >= 5]
    T = []
    for y in sorted(set(med.index.year)):
        s = med[med.index.year == y]
        pk = s[(s.index.month >= 5) & (s.index.month <= 9)]
        tr = s[(s.index.month >= 9) & (s.index.month <= 12)]
        if len(pk) and len(tr):
            T.append({"year": y, "peak_week": pk.idxmax().date(), "peak_median": np.exp(pk.max()),
                      "trough_week_sep_dec": tr.idxmin().date(), "trough_median": np.exp(tr.min()),
                      "fall_pct": 100 * (np.exp(tr.min() - pk.max()) - 1)})
    pd.DataFrame(T).round(1).to_csv(out / "e4_harvest_timing.csv", index=False)
    # dispersion across markets per month (coefficient of variation of monthly means)
    mm = a.assign(m=a.date.dt.to_period("M")).groupby(["m", "market"]).price.mean().reset_index()
    disp = mm.groupby("m").price.agg(markets="size", median="median", cv=lambda v: v.std() / v.mean())
    disp[disp.markets >= 5].round(3).to_csv(out / "e4_dispersion_by_month.csv")
    # which AFEX markets lead: 4-week changes, each market against the median of the others, shift +-4 weeks
    W = a.pivot_table(index="date", columns="market", values="lp")
    W = W.reindex(pd.date_range(W.index.min(), W.index.max(), freq="7D"))
    keep = [c for c in W.columns if W[c].notna().sum() >= 120]
    C4 = W[keep] - W[keep].shift(4)
    L = []
    for c in keep:
        others = C4.drop(columns=c).median(axis=1)
        for k in (-4, -2, 0, 2, 4):
            L.append({"market": c, "shift_weeks": k, "corr": C4[c].shift(k).corr(others),
                      "n": int((C4[c].shift(k).notna() & others.notna()).sum())})
    L = pd.DataFrame(L)
    piv = L.pivot(index="market", columns="shift_weeks", values="corr")
    piv["lead_minus_lag"] = piv[2] - piv[-2]     # >0: the market's past change lines up with the others now (it leads)
    piv.sort_values("lead_minus_lag", ascending=False).round(3).to_csv(out / "e4_market_leadership.csv")
    # latest weeks
    lt = a[a.date >= "2026-08-01"].pivot_table(index="date", columns="market", values="price")
    lt = lt.loc[:, lt.notna().sum() >= 3]
    lt.round(1).to_csv(out / "e4_latest_weeks.csv")
    api = afex_daily()
    api[api.date >= "2026-08-01"].to_csv(out / "e4_api_daily_since_aug.csv", index=False)


# ---------------------------------------------------------------- e5
def e5(out: Path, log: dict) -> None:
    f = fews_weekly()
    rows = []
    for mk, g in f.groupby("market"):
        s = g.set_index("date").price.sort_index()
        s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="7D"))
        ls = np.log(s)
        for h in (4, 13, 26):
            tgt = ls.shift(-h)
            mom4 = ls - ls.shift(4)
            drift = (ls - ls.shift(52)) / 52 * h
            # point-in-time seasonal: mean log change over the same calendar weeks in earlier years only
            # (same ISO week in earlier years: origin t-52k, target t-52k+h, known before t since h < 52)
            chg = (ls.shift(-h) - ls)
            wk = pd.Series(ls.index.isocalendar().week.values, index=ls.index)
            same = chg.groupby(wk).transform(lambda v: v.shift(1).expanding(min_periods=3).mean())
            d = pd.DataFrame({"market": mk, "origin": ls.index, "h": h, "actual": np.exp(tgt), "naive": s,
                              "drift": np.exp(ls + drift), "momentum": np.exp(ls + mom4 / 4 * h * 0.5),
                              "seasonal_pit": np.exp(ls + same)}).dropna(subset=["actual", "naive"])
            rows.append(d)
    X = pd.concat(rows, ignore_index=True)
    X = X[X.origin >= "2015-01-01"]
    S = []
    for per, s0, s1 in [("2015-2019", "2015-01-01", "2019-12-31"), ("2020-2024", "2020-01-01", "2024-12-31"),
                        ("2025-2026", "2025-01-01", "2100-01-01"), ("all", "2015-01-01", "2100-01-01")]:
        for h in (4, 13, 26):
            q = X[(X.h == h) & (X.origin >= s0) & (X.origin <= s1)].dropna(subset=["drift", "momentum", "seasonal_pit"])
            if not len(q):
                continue
            r = {"period": per, "h_weeks": h, "n": len(q)}
            for c in ["naive", "drift", "momentum", "seasonal_pit"]:
                r[f"{c}_MAPE"] = 100 * ((q[c] - q.actual).abs() / q.actual).mean()
            r["seasonal_vs_naive_pct"] = 100 * (1 - (q.seasonal_pit - q.actual).abs().mean() / (q.naive - q.actual).abs().mean())
            S.append(r)
    pd.DataFrame(S).round(2).to_csv(out / "e5_weekly_benchmarks.csv", index=False)


# ---------------------------------------------------------------- e6
def e6(out: Path, log: dict) -> None:
    f = fews_weekly()
    fw = f.set_index(["market", "date"]).price
    S = []
    runs = {"frozen (D-70)": "outputs/oos2026/fewsdiesel_h{h}", "quarterly (D-71)": "outputs/oos2026_quarterly/fewsdiesel_h{h}",
            "partial targets (D-72)": "outputs/oos2026_partial/fewsdiesel_h{h}",
            "real target (D-73)": "outputs/d73_oos_real/fewsdiesel_h{h}",
            "direction balance (D-73)": "outputs/d73_oos_balance/fewsdiesel_h{h}",
            "real + balance (D-73)": "outputs/d73_oos_real_balance/fewsdiesel_h{h}"}
    g = pd.read_parquet("data/oos_grid_2024_26.parquet").rename(columns={"horizon": "h"})
    allrows = []
    for lab, pat in runs.items():
        parts = []
        for h in (4, 13, 26):
            p = Path(pat.format(h=h)) / "predictions_paired.csv"
            if not p.exists():
                continue
            x = pd.read_csv(p, parse_dates=["origin"])
            parts.append(x[x.h == h])
        if not parts:
            continue
        p = pd.concat(parts).merge(g[["market", "origin", "h", "target", "stale_over_13w"]], on=["market", "origin", "h"], how="left")
        p["target"] = pd.to_datetime(p.target)
        p["weekly_actual"] = [fw.get((m, t), np.nan) for m, t in zip(p.market, p.target)]
        p = p[p.market.isin(CONTINUED) & ~p.stale_over_13w.astype(bool)]
        p["run"] = lab
        allrows.append(p)
        for h, q in p.groupby("h"):
            for basis in ("monthly (as in D-70)", "weekly, target week published"):
                v = q if basis.startswith("monthly") else q[q.weekly_actual.notna()]
                act = v.actual if basis.startswith("monthly") else v.weekly_actual
                S.append({"run": lab, "h_weeks": h, "actual": basis, "n": len(v),
                          "GRU_MAE": (v.GRU - act).abs().mean(), "naive_MAE": (v.naive - act).abs().mean(),
                          "vs_naive_pct": 100 * (1 - (v.GRU - act).abs().mean() / (v.naive - act).abs().mean())})
    pd.DataFrame(S).round(2).to_csv(out / "e6_oos_rescored_weekly.csv", index=False)
    # history: does AFEX 4-week momentum at the origin explain the production GRU's errors (2021-2024)?
    p = pd.read_csv("outputs/production_fxdaily_pit_extended/GRU_unconditional/predictions_paired.csv", parse_dates=["origin"])
    a = afex_weekly()
    A = a.pivot_table(index="date", columns="market", values="price")
    A = A.reindex(pd.date_range(A.index.min(), A.index.max(), freq="7D"))
    lA = np.log(A)
    med_mom = (lA - lA.shift(4)).median(axis=1)
    R = []
    for h, q in p[p.origin >= "2021-05-01"].groupby("h"):
        q = q.copy()
        q["afex_mom4"] = med_mom.reindex(q.origin).values
        q["gru_err"] = np.log(q.actual / q.GRU)
        q["naive_err"] = np.log(q.actual / q.naive)
        q = q.dropna(subset=["afex_mom4", "gru_err"])
        if len(q) < 30:
            continue
        b = np.polyfit(q.afex_mom4, q.gru_err, 1)
        # simple correction fitted on 2021-22, tested on 2023-24 (no look-ahead)
        tr, te = q[q.origin < "2023-01-01"], q[q.origin >= "2023-01-01"]
        bt = np.polyfit(tr.afex_mom4, tr.gru_err, 1) if len(tr) > 30 else [np.nan, np.nan]
        adj = te.GRU * np.exp(bt[0] * te.afex_mom4 + bt[1])
        R.append({"h_weeks": h, "n": len(q), "corr_afex_mom_vs_gru_error": q.afex_mom4.corr(q.gru_err),
                  "slope_all": b[0], "test_n_2023_24": len(te),
                  "GRU_MAE_test": (te.GRU - te.actual).abs().mean(), "GRU_plus_afex_MAE_test": (adj - te.actual).abs().mean(),
                  "naive_MAE_test": (te.naive - te.actual).abs().mean()})
    pd.DataFrame(R).round(3).to_csv(out / "e6_afex_momentum_vs_gru_errors.csv", index=False)


def e9(out: Path, log: dict) -> None:
    """Momentum, retail / yellow as leading signals, AFEX API lead-lag, weekly noise."""
    R = []
    a, f = afex_weekly(), fews_weekly()
    A = np.log(a.pivot_table(index="date", columns="market", values="price"))
    A = A.reindex(pd.date_range(A.index.min(), A.index.max(), freq="7D"))
    F = np.log(f.pivot_table(index="date", columns="market", values="price"))
    F = F.reindex(pd.date_range(F.index.min(), F.index.max(), freq="7D"))
    for W, lab, s0, s1 in [(A, "AFEX", "2021-01-01", "2024-12-31"), (A, "AFEX", "2025-01-01", "2026-12-31"),
                           (F, "FEWS NET", "2015-01-01", "2024-12-31"), (F, "FEWS NET", "2025-12-01", "2026-12-31")]:
        W = W[(W.index >= s0) & (W.index <= s1)]
        for k in (4, 13):
            d = pd.concat([(W - W.shift(k)).stack(), (W.shift(-k) - W).stack()], axis=1).dropna()
            R.append({"series": lab, "period": f"{s0[:4]}-{s1[:4]}", "k_weeks": k, "n": len(d),
                      "corr_past_vs_next": d.corr().iloc[0, 1], "same_sign_pct": 100 * ((d[0] > 0) == (d[1] > 0)).mean()})
    pd.DataFrame(R).round(3).to_csv(out / "e9_momentum.csv", index=False)
    mo = {s: fews_monthly(s).pivot(index="month", columns="market", values="price")
          for s in ["white_wholesale", "white_retail", "yellow_wholesale"]}
    Y = []
    for s in ["white_retail", "yellow_wholesale"]:
        idx = pd.period_range(mo["white_wholesale"].index.min(), mo["white_wholesale"].index.max(), freq="M")
        ww, xx = np.log(mo["white_wholesale"]).reindex(idx), np.log(mo[s]).reindex(idx)
        d = pd.concat([(ww.shift(-1) - ww).stack(), (ww - ww.shift(1)).stack(), (xx - xx.shift(1)).stack()], axis=1,
                      keys=["y", "own", "x"]).dropna()
        X = np.column_stack([np.ones(len(d)), d.own, d.x])
        b = np.linalg.lstsq(X, d.y, rcond=None)[0]
        e = d.y - X @ b
        se = np.sqrt(np.diag((e @ e) / (len(d) - 3) * np.linalg.inv(X.T @ X)))
        Y.append({"signal": s, "n": len(d), "coef_own_change": b[1], "coef_signal_change": b[2], "t_signal": b[2] / se[2],
                  "corr_same_month_changes": d.own.corr(d.x), "median_level_ratio": (np.exp(xx) / np.exp(ww)).stack().median()})
    pd.DataFrame(Y).round(3).to_csv(out / "e9_retail_yellow_lead.csv", index=False)
    api = afex_daily().assign(m=lambda x: x.date.dt.to_period("M")).groupby("m").price.mean()
    fm = fews_monthly()
    fa = fm[fm.market.isin(CONTINUED)].pivot(index="month", columns="market", values="price")
    idx = pd.period_range("2023-06", fa.index.max(), freq="M")
    api, fa = np.log(api.reindex(idx)), np.log(fa.reindex(idx))
    fmed, ac = (fa - fa.shift(1)).median(axis=1), api - api.shift(1)
    pd.DataFrame([{"api_shift_months": k, "corr": fmed.corr(ac.shift(k)), "n": int((fmed.notna() & ac.shift(k).notna()).sum())}
                  for k in (-2, -1, 0, 1, 2)]).round(3).to_csv(out / "e9_api_leadlag.csv", index=False)
    log["e9"] = {lab: {"median_abs_weekly_change_pct": float((100 * (W - W.shift(1)).abs().stack()).median()),
                       "share_weeks_unchanged_pct": float(100 * ((W - W.shift(1)).stack() == 0).mean())}
                 for lab, W in [("AFEX 2021-04..2024-09", A[(A.index >= "2021-04-01") & (A.index <= "2024-09-30")]),
                                ("FEWS NET 2021-04..2024-09", F[(F.index >= "2021-04-01") & (F.index <= "2024-09-30")])]}


def month_weeks() -> pd.DataFrame:
    f = fews_weekly()
    f["month"] = f.date.dt.to_period("M")
    return f.sort_values("date").groupby(["market", "month"]).agg(mean=("price", "mean"), last=("price", "last"),
                                                                    n=("price", "size")).reset_index()


def e10(out: Path, log: dict) -> None:
    """The month's last weekly quote vs the monthly mean as a do-nothing forecast of the next months."""
    g = month_weeks().sort_values(["market", "month"])
    for h in (1, 3, 6):
        g[f"next{h}"] = g.groupby("market")["mean"].shift(-h)
        g[f"gap{h}"] = [x.n if pd.notna(x) else np.nan for x in (g.groupby("market")["month"].shift(-h) - g.month)]
    R = []
    for per, s0, s1 in [("2015-2019", "2015-01", "2019-12"), ("2020-Sep 2024", "2020-01", "2024-09"),
                        ("Dec 2025-Oct 2026", "2025-12", "2026-12"), ("all 2015 on", "2015-01", "2026-12")]:
        for h in (1, 3, 6):
            q = g[(g.month >= pd.Period(s0, "M")) & (g.month <= pd.Period(s1, "M")) & (g.n >= 3) & (g[f"gap{h}"] == h)]
            q = q.dropna(subset=[f"next{h}"])
            e = lambda c: 100 * ((q[c] - q[f"next{h}"]).abs() / q[f"next{h}"]).mean()
            R.append({"period": per, "h_months": h, "n": len(q), "MAPE_month_mean": e("mean"), "MAPE_last_week": e("last"),
                      "last_vs_mean_gain_pct": 100 * (1 - (q["last"] - q[f"next{h}"]).abs().mean() / (q["mean"] - q[f"next{h}"]).abs().mean()),
                      "corr_exit_vs_next_change": np.log(q["last"] / q["mean"]).corr(np.log(q[f"next{h}"] / q["mean"]))})
    pd.DataFrame(R).round(2).to_csv(out / "e10_last_week_as_origin.csv", index=False)
    oc = g[g.month == g.month.max()][["market", "month", "mean", "last", "n"]].copy()
    oc["exit_pct"] = 100 * (oc["last"] / oc["mean"] - 1)
    oc.round(2).to_csv(out / "e10_latest_month_exit.csv", index=False)


def e11(out: Path, log: dict) -> None:
    """Production joint forecast x (last week / month mean)^w, w fitted on targets known by each origin (>= 100)."""
    g = month_weeks()
    j = pd.read_csv("outputs/joint_forecast/backtest/pairs.csv", parse_dates=["origin", "target"])
    j["month"] = j.origin.dt.to_period("M")
    x = j.merge(g, on=["market", "month"], how="left")
    x["exit"] = np.log(x["last"] / x["mean"])
    x = x[(x.n >= 3) & x.exit.notna() & ((x["mean"] / x.p0 - 1).abs() < 0.005)].sort_values("origin")
    parts, W = [], {}
    for h, q in x.groupby("h"):
        q = q.copy()
        q["y"] = np.log(q.actual / q.joint)
        ws = {}
        for o in q.origin.unique():
            tr = q[q.target <= o]
            ws[o] = (tr.exit * tr.y).sum() / (tr.exit ** 2).sum() if len(tr) >= 100 else np.nan
        q["w"] = q.origin.map(ws)
        q["adj"] = q.joint * np.exp(q.w * q.exit)
        W[int(h)] = float(q.w.dropna().iloc[-1]) if q.w.notna().any() else None
        parts.append(q)
    X = pd.concat(parts)
    X = X[X.w.notna()]
    R = []
    for per, s0, s1 in [("2017-2019", "2017", "2019-12-31"), ("2020-Sep 2024", "2020", "2024-09-30"),
                        ("Oct 2024-Aug 2026", "2024-10-01", "2100"), ("all", "2000", "2100")]:
        for h, q in X[(X.target >= s0) & (X.target <= s1)].groupby("h"):
            m = lambda c: 100 * ((q[c] - q.actual).abs() / q.actual).mean()
            d = ((q.joint - q.actual).abs() - (q.adj - q.actual).abs()).groupby(q.target).mean()
            R.append({"period": per, "h": h, "n": len(q), "naive": m("naive"), "last_week_naive": m("last"), "joint": m("joint"),
                      "joint_exit_adjusted": m("adj"),
                      "gain_vs_joint_pct": 100 * (1 - (q.adj - q.actual).abs().mean() / (q.joint - q.actual).abs().mean()),
                      "t_gain_by_target_month": d.mean() / (d.std() / np.sqrt(len(d))) if len(d) > 2 else np.nan})
    pd.DataFrame(R).round(3).to_csv(out / "e11_joint_with_weekly_exit.csv", index=False)
    log["e11"] = {"latest_weight_by_h": W}
    # illustration on the published 11 Nov forecast (not a production change)
    pub = pd.read_csv("outputs/joint_forecast/predictions/2026-11-11.csv")
    oc = g[g.month == pd.Period("2026-10", "M")][["market", "mean", "last"]]
    z = pub.merge(oc, on="market", how="left")
    z["w"] = z.h.map(W)
    z["joint_exit_adjusted"] = z.joint * np.exp(z.w * np.log(z["last"] / z["mean"]))
    z[["market", "h", "joint", "mean", "last", "w", "joint_exit_adjusted"]].round(2).to_csv(out / "e11_published_2026-11-11_exit_adjusted.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/weekly_afex_20261113")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lp = out / "log.json"
    log = json.load(open(lp)) if lp.exists() else {}
    for k, fn in [("e1", e1), ("e2", e2), ("e3", e3), ("e4", e4), ("e5", e5), ("e6", e6), ("e7", e7), ("e8", e8), ("e9", e9), ("e10", e10), ("e11", e11)]:
        if a.only and k not in a.only:
            continue
        fn(out, log)
        print("done", k, flush=True)
    json.dump(log, open(lp, "w"), indent=1, default=str)



# ---------------------------------------------------------------- e7 / e8 (added after the first results)
def seasonal_pit_weekly() -> pd.DataFrame:
    """Point-in-time seasonal change per market, origin week and horizon: mean of the same ISO week's h-week log change
    in earlier years (at least 3), computed on the FEWS NET weekly series."""
    f = fews_weekly()
    out = []
    for mk, g in f.groupby("market"):
        s = g.set_index("date").price.sort_index()
        ls = np.log(s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="7D")))
        wk = pd.Series(ls.index.isocalendar().week.values, index=ls.index)
        for h in (4, 13, 26):
            chg = ls.shift(-h) - ls
            same = chg.groupby(wk).transform(lambda v: v.shift(1).expanding(min_periods=3).mean())
            out.append(pd.DataFrame({"market": mk, "origin": ls.index, "h": h, "seas": same.values}))
    return pd.concat(out).dropna()


def seasonal_pit_monthly(panel: str = "data/panel_monthly_gapfilled_pit.parquet") -> pd.DataFrame:
    """Same idea on the production monthly panel (FEWS NET observed months only), horizons 1, 3, 6 months; a change is
    usable from origin o only if its target month is at or before o (known by the forecast date)."""
    p = pd.read_parquet(panel)
    p["date"] = pd.to_datetime(p.date)
    p = p[p.price_flag == "observed"]
    out = []
    for mk, g in p.groupby("market"):
        ls = np.log(g.set_index("date").price.sort_index())
        ls = ls.reindex(pd.date_range(ls.index.min(), ls.index.max(), freq="MS"))
        for h in (1, 3, 6):
            chg = ls.shift(-h) - ls
            for o in ls.index:
                past = chg[(chg.index.month == o.month) & (chg.index + pd.DateOffset(months=h) <= o)].dropna()
                if len(past) >= 3:
                    out.append({"market": mk, "origin": o, "h": h, "seas": past.mean()})
    return pd.DataFrame(out)


def e7(out: Path, log: dict) -> None:
    """Old weekly production GRU (D-68, 2015-2024 backtest) against naive and the seasonal benchmark, same pairs."""
    p = pd.read_csv("outputs/production_fxdaily_pit_extended/GRU_unconditional/predictions_paired.csv", parse_dates=["origin"])
    s = seasonal_pit_weekly()
    x = p.merge(s, on=["market", "origin", "h"], how="inner")
    x["seasonal"] = x.naive * np.exp(x.seas)
    x["gru_seas_avg"] = np.sqrt(x.GRU * x.seasonal)
    S = []
    for per, s0, s1 in [("2015-2019", "2015", "2019-12-31"), ("2020-2024", "2020", "2024-12-31"), ("all", "2000", "2100")]:
        for h, q in x[(x.origin >= s0) & (x.origin <= s1)].groupby("h"):
            r = {"period": per, "h_weeks": h, "n": len(q)}
            for c in ["naive", "GRU", "seasonal", "gru_seas_avg"]:
                r[f"{c}_MAE"] = (q[c] - q.actual).abs().mean()
                r[f"{c}_MAPE"] = 100 * ((q[c] - q.actual).abs() / q.actual).mean()
            for c in ["GRU", "seasonal", "gru_seas_avg"]:
                r[f"{c}_vs_naive_pct"] = 100 * (1 - r[f"{c}_MAE"] / r["naive_MAE"])
            S.append(r)
    pd.DataFrame(S).round(2).to_csv(out / "e7_old_weekly_gru_vs_seasonal.csv", index=False)
    log["e7"] = {"pairs": int(len(x)), "pairs_in_gru_file": int(len(p))}


def e8(out: Path, log: dict) -> None:
    """Production joint forecast (monthly backtest) against naive and the monthly seasonal benchmark, same pairs."""
    j = pd.read_csv("outputs/joint_forecast/backtest/pairs.csv", parse_dates=["origin"])
    s = seasonal_pit_monthly()
    x = j.merge(s, on=["market", "origin", "h"], how="inner")
    x["seasonal"] = x.p0 * np.exp(x.seas)
    x["joint_seas_avg"] = np.sqrt(x.joint * x.seasonal)
    S = []
    for per, s0, s1 in [("2017-2019 targets", "2017", "2019-12-31"), ("2020-Sep 2024", "2020", "2024-09-30"),
                        ("Oct 2024-Aug 2026", "2024-10-01", "2100"), ("all", "2000", "2100")]:
        q0 = x[(x.target >= s0) & (x.target <= s1)]
        for h, q in q0.groupby("h"):
            r = {"period": per, "h_months": h, "n": len(q)}
            for c in ["naive", "joint", "GRU", "recommended", "seasonal", "joint_seas_avg"]:
                r[f"{c}_MAPE"] = 100 * ((q[c] - q.actual).abs() / q.actual).mean()
            for c in ["joint", "seasonal", "joint_seas_avg"]:
                r[f"{c}_vs_naive_pct"] = 100 * (1 - (q[c] - q.actual).abs().mean() / (q.naive - q.actual).abs().mean())
            S.append(r)
    pd.DataFrame(S).round(2).to_csv(out / "e8_joint_vs_seasonal_monthly.csv", index=False)
    log["e8"] = {"pairs": int(len(x)), "pairs_in_joint_backtest": int(len(j))}


if __name__ == "__main__":
    main()
