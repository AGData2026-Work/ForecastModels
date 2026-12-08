"""
Joint forecast: GRU (production) combined with the analyst's Inflation Adjusted model (2026-10-26); FEWSNET production
since D-78. Pack v8.1 (D-83, 2026-11-30): analyst weights 0.75 / 0.50 / 0.25, GRU alone (flagged) where the analyst's
model has no forecast, and a delivered client file (`live --client-out`) next to the internal one.

    python src/joint_forecast.py evaluate --analyst outputs/joint_forecast/analyst_forecasts.csv \
        --out outputs/joint_forecast/backtest
    python src/joint_forecast.py live --analyst outputs/joint_forecast/analyst_forecasts.csv \
        --gru outputs/production_monthly_parity_serving/predictions/2026-10-12.csv \
        --out outputs/joint_forecast/predictions/2026-10-12.csv

The combination averages the two models' predicted changes in log terms, weighted by horizon (ANALYST_WEIGHT below) and applies the result to OUR origin price:
joint = p0_gru x (gru / p0_gru)^(1 - w) x (analyst / p0_analyst)^w, w the analyst weight at the horizon (w = 0.5 is the
plain geometric mean scored in the 21 Oct head to head). Where the two origin prices agree (every FEWS NET observed
month) this equals the weighted geometric mean of the two forecasts. Where they differ (filled months: his fills come from the data team file, ours from panel v3) each model keeps its own
predicted change and the joint forecast starts from our published price; the gap is reported per row.

evaluate: production GRU forecasts (outputs/d75_monthly_parity_pit_lbens/h{1,3,6}/predictions_paired.csv; pack v7: lookback ensemble at 3 and 6 months) and the analyst's,
on shared (market, origin, horizon), scored on FEWS NET observed actuals against naive on the same pairs; periods all
years, 2019-24, 2025-26 and Oct 2024 to Aug 2026; Diebold-Mariano p for joint vs GRU; the two-period keep rule.

live: also writes 80% and 90% ranges, the production method applied to the joint forecast: quantiles of every past
miss whose target month is at or before the origin (GRU alone before Jan 2017), per horizon. At 1 month the misses are
the market's own (at least N_MIN_OWN, else pooled; owner decision 2026-11-06 after src/range_per_market.py: interval
score 3.2% better, t -3.7, calm markets narrower, volatile wider); at 3 and 6 months pooled over markets. Past misses are
scored on the production grid's actuals (FEWS NET's revised Jul/Aug 2026 since 2026-11-06).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from metrics import diebold_mariano, mae, mape  # noqa: E402

EVAL = "outputs/d75_monthly_parity_pit_lbens/h{h}/predictions_paired.csv"   # pack v7: GRU lookback ensemble at 3 and 6 months (src/gru_lookback_ensemble.py); 1 month = production GRU
PERIODS = [("All years", "2000-01-01", "2100-01-01"), ("2019-24", "2019-01-01", "2024-12-31"),
           ("2025-26", "2025-01-01", "2100-01-01"), ("Oct 2024 to Aug 2026", "2024-10-01", "2100-01-01")]


# Production weights (owner decision 2026-11-30, D-83, pack v8.1): weight on the analyst's predicted change, the rest on
# the GRU's. History: 0.75 / 0.50 / 0.25 approved 2026-11-18; 0.75 / 0.60 / 0.60 tried from 2026-11-20 (weight grid);
# back to 0.75 / 0.50 / 0.25 on 2026-11-30. `--weights 0.5 0.5 0.5` reproduces pack v8 (50/50), `0.75 0.6 0.6` the 20 Nov run.
ANALYST_WEIGHT = {1: 0.75, 3: 0.50, 6: 0.25}
PACK_V8_WEIGHT = {1: 0.50, 3: 0.50, 6: 0.50}


def set_weights(w1: float, w3: float, w6: float) -> None:
    ANALYST_WEIGHT.update({1: w1, 3: w3, 6: w6})


def combine(gru: pd.Series, p0_gru: pd.Series, analyst: pd.Series, p0_analyst: pd.Series, h=None) -> pd.Series:
    """Weighted geometric mean of the two predicted changes, applied to our origin price:
    p0_gru x (gru / p0_gru)^(1 - w) x (analyst / p0_analyst)^w, w = ANALYST_WEIGHT[h] (a scalar h or a per-row Series).
    With w = 0.5 this is the pack v8 formula p0_gru x sqrt((gru / p0_gru) x (analyst / p0_analyst))."""
    if h is None:
        raise ValueError("combine needs the horizon h to pick the analyst weight")
    w = h.map(ANALYST_WEIGHT).astype(float) if isinstance(h, pd.Series) else ANALYST_WEIGHT[int(h)]
    return p0_gru * np.exp((1 - w) * np.log(gru / p0_gru) + w * np.log(analyst / p0_analyst))


def load_analyst(path: str) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["origin", "target"])


def evaluate(analyst: pd.DataFrame, out: Path) -> pd.DataFrame:
    rows, pairs = [], []
    for h in (1, 3, 6):
        g = pd.read_csv(EVAL.format(h=h), parse_dates=["origin"]).query("h == @h")
        g["target"] = g.origin + pd.DateOffset(months=h)
        x = g.merge(analyst[analyst.h == h][["market", "origin", "p0", "recommended"]], on=["market", "origin"])
        x["joint"] = combine(x.GRU, x.origin_price, x.recommended, x.p0, h)
        x["p0_gap_pct"] = 100 * (x.p0 / x.origin_price - 1)
        pairs.append(x)
        for per, a, z in PERIODS:
            s = x[(x.target >= a) & (x.target <= z)].sort_values(["market", "origin"])
            n = mae(s.actual, s.naive)
            r = dict(h=h, period=per, n=len(s), naive_mape=mape(s.actual, s.naive))
            for col, lab in [("GRU", "gru"), ("recommended", "analyst"), ("joint", "joint")]:
                r[f"{lab}_mape"] = mape(s.actual, s[col])
                r[f"{lab}_vs_naive_pct"] = 100 * (n - mae(s.actual, s[col])) / n
            r["p_joint_vs_gru"] = diebold_mariano(s.actual.values, s.joint.values, s.GRU.values, h, groups=s.market.values)["dm_p"]
            rows.append(r)
    t = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    t.round(4).to_csv(out / "summary.csv", index=False)
    pd.concat(pairs).to_csv(out / "pairs.csv", index=False)
    k = t[t.period.isin(["2019-24", "2025-26"])].assign(gain=lambda d: d.joint_vs_naive_pct - d.gru_vs_naive_pct)
    k = k.pivot(index="h", columns="period", values="gain")
    k["keep_rule"] = (k["2019-24"] > 0) & (k["2025-26"] > 0)
    k.round(2).to_csv(out / "keep_rule.csv")
    return t, k


PER_MARKET_HORIZONS = (1,)   # horizons whose ranges use the market's own past misses (owner decision 2026-11-06)
N_MIN_OWN = 24               # fewer own misses than this: pooled
GRID = "data/monthly_grid_gapfilled_pit.parquet"


def revised_actuals(x: pd.DataFrame, h: int) -> pd.DataFrame:
    """Replace `actual` by the production grid's (FEWS NET observed, incl. later revisions such as Jul/Aug 2026)."""
    g = pd.read_parquet(GRID).query("horizon == @h")[["market", "origin", "actual"]].rename(columns={"actual": "actual_grid"})
    g["origin"] = pd.to_datetime(g.origin)
    x = x.merge(g, on=["market", "origin"], how="left")
    x["actual"] = x.actual_grid.fillna(x.actual)
    return x.drop(columns="actual_grid")


def range_quantiles(e: np.ndarray, markets: np.ndarray, market: str, h: int, q) -> tuple[np.ndarray, str, int]:
    """The production range rule: (quantiles, method, misses used)."""
    if h in PER_MARKET_HORIZONS:
        own = e[markets == market]
        if len(own) >= N_MIN_OWN:
            return np.quantile(own, q), "own market", len(own)
    return np.quantile(e, q), "pooled", len(e)


def past_misses(analyst: pd.DataFrame, h: int, until: pd.Timestamp) -> pd.DataFrame:
    """market and e = log(actual / joint) for every production forecast whose target month is at or before `until`
    (known by the forecast date); before the analyst's first forecast (Jan 2017) the joint falls back to the GRU alone."""
    g = pd.read_csv(EVAL.format(h=h), parse_dates=["origin"]).query("h == @h")
    g = revised_actuals(g, h)
    g["target"] = g.origin + pd.DateOffset(months=h)
    x = g.merge(analyst[analyst.h == h][["market", "origin", "p0", "recommended"]], on=["market", "origin"], how="left")
    x["joint"] = combine(x.GRU, x.origin_price, x.recommended, x.p0, h).fillna(x.GRU)
    x = x[x.target <= until]
    return pd.DataFrame({"market": x.market.to_numpy(), "e": np.log(x.actual / x.joint).to_numpy()})


def past_misses_gru(h: int, until: pd.Timestamp) -> pd.DataFrame:
    """As past_misses, for the GRU alone: ranges for a market published GRU only (no analyst forecast, D-83)."""
    g = pd.read_csv(EVAL.format(h=h), parse_dates=["origin"]).query("h == @h")
    g = revised_actuals(g, h)
    g = g[g.origin + pd.DateOffset(months=h) <= until]
    return pd.DataFrame({"market": g.market.to_numpy(), "e": np.log(g.actual / g.GRU).to_numpy()})


def live(analyst: pd.DataFrame, gru_path: str, out: Path, gru_fallback: str | None = None) -> pd.DataFrame:
    g = pd.read_csv(gru_path, parse_dates=["origin"])
    fell_back = set()
    if gru_fallback:
        # markets with no price in the latest month (e.g. Ibadan, Maiduguri, Mubi when the latest month is a stand-in
        # month without them) keep their forecast from the earlier month's GRU file, flagged in `note`
        f = pd.read_csv(gru_fallback, parse_dates=["origin"])
        f = f[~f.market.isin(g.market)]
        fell_back = set(f.market)
        g = pd.concat([g, f], ignore_index=True)
    a = analyst[["market", "origin", "h", "p0", "recommended"]]
    x = g.merge(a, on=["market", "origin", "h"], how="left")
    x["joint"] = combine(x.forecast_price, x.origin_price, x.recommended, x.p0, x.h)
    # no analyst forecast for this market and origin: publish the GRU alone, flagged (owner decision 2026-11-30, D-83)
    gru_only = x.recommended.isna()
    x.loc[gru_only, "joint"] = x.loc[gru_only, "forecast_price"]
    x = x.rename(columns={"origin_price": "origin_price_gru", "p0": "origin_price_analyst",
                          "forecast_price": "gru", "recommended": "inflation_adjusted"})
    x["origin_price_gap_pct"] = 100 * (x.origin_price_analyst / x.origin_price_gru - 1)
    # 80% and 90% ranges: the production method (range_quantiles: past misses known by the forecast date, the
    # market's own at 1 month, pooled at 3 and 6), applied to the joint forecast
    for h in sorted(x.h.unique()):
        r = past_misses(analyst, int(h), x.origin.max())
        rg = past_misses_gru(int(h), x.origin.max())
        for i in x.index[x.h == h]:
            src = rg if gru_only.at[i] else r   # GRU-only rows get the GRU's own past misses
            e, mk = src.e.to_numpy(), src.market.to_numpy()
            q, how, n = range_quantiles(e, mk, x.at[i, "market"], int(h), [0.05, 0.10, 0.90, 0.95])
            x.loc[i, ["lo90", "lo80", "hi80", "hi90"]] = x.at[i, "joint"] * np.exp(q)
            x.loc[i, ["range_method", "n_past_misses"]] = [how, n]
    x["note"] = np.where(x.inflation_adjusted.isna(), "GRU only: no analyst forecast for this market and origin",
                         np.where(x.origin_price_gap_pct.abs() > 1, "origin prices differ by more than 1%", ""))
    if fell_back:
        later = g.origin.max().strftime("%Y-%m")
        msg = f"no price for {later}; forecast from this earlier month"
        k = x.market.isin(fell_back)
        x.loc[k, "note"] = np.where(x.loc[k, "note"] == "", msg, x.loc[k, "note"] + "; " + msg)
    cols = ["market", "origin", "h", "origin_price_gru", "origin_price_analyst", "origin_price_gap_pct", "gru",
            "inflation_adjusted", "joint", "lo80", "hi80", "lo90", "hi90", "range_method", "n_past_misses", "note"]
    out.parent.mkdir(parents=True, exist_ok=True)
    x[cols].round(2).to_csv(out, index=False)
    return x[cols]


PANEL = "data/panel_monthly_gapfilled_pit.parquet"
CLIENT_COLS = ["market", "state", "forecast_date", "price_month", "target_month", "horizon_months", "forecast_ngn_per_kg",
               "lo80_ngn_per_kg", "hi80_ngn_per_kg", "lo90_ngn_per_kg", "hi90_ngn_per_kg", "latest_price_ngn_per_kg",
               "latest_price_source", "gru_only", "from_earlier_month", "note"]


def client_file(x: pd.DataFrame, out: Path, panel: str = PANEL) -> pd.DataFrame:
    """The delivered (client) file, D-83: one row per market and horizon, forecast and ranges in NGN/kg, the latest
    price it starts from and whether that price is FEWS NET observed or a stand-in, and the two flags. Forecast date is
    the 15th of the month after the latest price month. The internal file (all model columns) is written by live()."""
    p = pd.read_parquet(panel, columns=["market", "date", "state", "price", "price_flag"])
    p["date"] = pd.to_datetime(p.date)
    c = x.merge(p.rename(columns={"date": "origin"}), on=["market", "origin"], how="left")
    c["forecast_date"] = (c.origin + pd.DateOffset(months=1) + pd.DateOffset(days=14)).dt.strftime("%Y-%m-%d")
    c["price_month"] = c.origin.dt.strftime("%Y-%m")
    c["target_month"] = c.apply(lambda r: (r.origin + pd.DateOffset(months=int(r.h))).strftime("%Y-%m"), axis=1)
    c["horizon_months"] = c.h.astype(int)
    c["latest_price_source"] = np.where(c.price_flag == "observed", "FEWS NET",
                                        "stand-in (" + c.price_flag.fillna("unknown").astype(str) + ")")
    c["gru_only"] = c.inflation_adjusted.isna()
    c["from_earlier_month"] = c.note.str.contains("forecast from this earlier month", regex=False)
    c = c.rename(columns={"joint": "forecast_ngn_per_kg", "lo80": "lo80_ngn_per_kg", "hi80": "hi80_ngn_per_kg",
                          "lo90": "lo90_ngn_per_kg", "hi90": "hi90_ngn_per_kg", "origin_price_gru": "latest_price_ngn_per_kg"})
    c = c[CLIENT_COLS].sort_values(["horizon_months", "market"]).round(2)
    out.parent.mkdir(parents=True, exist_ok=True)
    c.to_csv(out, index=False)
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["evaluate", "live"])
    ap.add_argument("--analyst", required=True)
    ap.add_argument("--gru", default=None)
    ap.add_argument("--gru-fallback", default=None, help="live: an earlier GRU prediction file used for markets missing from --gru")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", type=float, nargs=3, metavar=("W1", "W3", "W6"), default=None,
                    help="analyst weight at 1, 3, 6 months (default 0.75 0.50 0.25, D-83; 0.5 0.5 0.5 = pack v8)")
    ap.add_argument("--client-out", default=None, help="live: also write the delivered (client) file here (D-83)")
    ap.add_argument("--panel", default=PANEL, help="live: monthly panel for state and latest-price source (client file)")
    a = ap.parse_args()
    if a.weights:
        set_weights(*a.weights)
    print("analyst weight by horizon:", ANALYST_WEIGHT)
    an = load_analyst(a.analyst)
    pd.set_option("display.width", 250)
    if a.mode == "evaluate":
        t, k = evaluate(an, Path(a.out))
        print(t.round(2).to_string(index=False)); print("\nkeep rule (joint minus GRU, points vs naive):\n", k.round(2).to_string())
    else:
        x = live(an, a.gru, Path(a.out), a.gru_fallback)
        print(x.round(1).to_string(index=False))
        if a.client_out:
            client_file(x, Path(a.client_out), a.panel)
            print("client file:", a.client_out)


if __name__ == "__main__":
    main()
