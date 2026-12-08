"""
The house scoring standard. Every run in the hub is scored by this file and nothing else, so two people's numbers are
always comparable. The cushion is a store setting (`hub standard`), recorded with who changed it and why; the default is
0.5%, the standard quoted with pack v8.1 (owner, 27-30 Nov 2026; it replaced the 0.1% of 20 Nov).

  * Actuals are official FEWS NET observed prices only (price_flag == "observed" in the data vintage). No interpolated,
    direct-fill or stand-in prices, at the target or at the origin.
  * Cushion c (default 0.5%). An error within c% of the actual counts as 0 for MAE and MAPE; larger errors count in full
    (v8.1 rule).
  * Direction first. An actual move under c% either way is a flat month, and a flat month counts as right.
    Strict and drop variants are kept alongside for reference.
  * Comparisons between two runs only ever use identical pairs (same market, origin, horizon, kind).

Forecast file contract (CSV), one row per forecast:
  required  market, origin (YYYY-MM-01), h (months), origin_price, forecast
  optional  target (default origin + h months), kind (backtest | realtime; default backtest; realtime = a forecast as
            it was or would have been made on the day: as published, or a real-time replay), source (free text, e.g.
            "as published" or "replay"),
            origin_observed (true/false; overrides the vintage flag, used when the origin price came from an earlier
            vintage, as with real-time replays), plus any component columns (gru, analyst, ...) which are kept but not scored.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

CUSHION_PCT = 0.5
KINDS = ("backtest", "realtime")
KEY = ["market", "origin", "h", "kind"]
REQUIRED = ["market", "origin", "h", "origin_price", "forecast"]


class ForecastFileError(ValueError):
    pass


def load_forecasts(path_or_df) -> pd.DataFrame:
    f = path_or_df.copy() if isinstance(path_or_df, pd.DataFrame) else pd.read_csv(path_or_df)
    missing = [c for c in REQUIRED if c not in f.columns]
    if missing:
        raise ForecastFileError(f"forecast file is missing column(s): {', '.join(missing)}")
    f["origin"] = pd.to_datetime(f["origin"])
    f["h"] = f["h"].astype(int)
    if "target" not in f.columns:
        f["target"] = [o + pd.DateOffset(months=int(h)) for o, h in zip(f.origin, f.h)]
    f["target"] = pd.to_datetime(f["target"])
    if "kind" not in f.columns:
        f["kind"] = "backtest"
    bad = sorted(set(f.kind) - set(KINDS))
    if bad:
        raise ForecastFileError(f"unknown kind(s) {bad}; use one of {KINDS}")
    for c in ("origin_price", "forecast"):
        f[c] = pd.to_numeric(f[c], errors="coerce")
        if f[c].isna().any():
            raise ForecastFileError(f"{c} has {int(f[c].isna().sum())} blank or non-numeric values")
        if (f[c] <= 0).any():
            raise ForecastFileError(f"{c} has zero or negative values")
    dup = f.duplicated(KEY)
    if dup.any():
        ex = f.loc[dup, KEY].head(3).to_dict("records")
        raise ForecastFileError(f"{int(dup.sum())} duplicate (market, origin, h, kind) rows, e.g. {ex}")
    if "origin_observed" in f.columns:            # blank = use the vintage flag; anything else must be true/false
        v = f["origin_observed"].map(lambda x: None if pd.isna(x) or str(x).strip() == "" else str(x).strip().lower())
        bad = sorted(set(v.dropna()) - {"true", "false", "1", "0", "yes", "no", "1.0", "0.0"})
        if bad:
            raise ForecastFileError(f"origin_observed has values {bad}; use true, false or leave blank")
        f["origin_observed"] = v.map(lambda x: None if x is None else x in ("true", "1", "yes", "1.0"))
    return f


def observed_prices(panel: pd.DataFrame) -> pd.Series:
    p = panel.copy()
    p["date"] = pd.to_datetime(p["date"])
    return p[p["price_flag"] == "observed"].set_index(["market", "date"])["price"]


def attach_actuals(f: pd.DataFrame, obs: pd.Series) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Keep pairs where the target and the origin are FEWS NET observed. Returns the kept pairs and a drop log."""
    f = f.copy()
    f["actual"] = [obs.get((m, t), np.nan) for m, t in zip(f.market, f.target)]
    idx = set(obs.index)
    o_ok = np.array([(m, o) in idx for m, o in zip(f.market, f.origin)])
    if "origin_observed" in f.columns:
        given = f["origin_observed"].values
        o_ok = np.array([g if g is not None else d for g, d in zip(given, o_ok)], dtype=bool)
    t_ok = f["actual"].notna().values
    log = {"rows_in": len(f), "dropped_target_not_observed": int((~t_ok).sum()),
           "dropped_origin_not_observed": int((t_ok & ~o_ok).sum()), "rows_scored": int((t_ok & o_ok).sum())}
    return f[t_ok & o_ok].reset_index(drop=True), log


def metrics(forecast, actual, origin_price, cushion_pct: float = CUSHION_PCT) -> Dict[str, float]:
    f, y, p0 = (np.asarray(v, dtype=float) for v in (forecast, actual, origin_price))
    n = len(y)
    if n == 0:
        return {"n": 0}
    c = cushion_pct / 100
    fm, am = f / p0 - 1, y / p0 - 1
    strict = np.sign(fm) == np.sign(am)
    flat = np.abs(am) < c
    e = np.abs(f - y)
    ec = np.where(e <= c * y, 0.0, e)            # within the cushion counts as 0; larger errors count in full (v8.1)
    free = strict | flat
    return dict(
        n=n,
        dir_right=int(free.sum()), dir_pct=100 * free.mean(),                      # headline: flat months count as right
        MAE=ec.mean(), MAPE=100 * (ec / y).mean(),                                  # headline: with the cushion
        n_flat=int(flat.sum()),
        dir_strict_pct=100 * strict.mean(),
        dir_drop_pct=100 * strict[~flat].mean() if (~flat).any() else np.nan,
        MAE_raw=e.mean(), MAPE_raw=100 * (e / y).mean(),
        naive_MAE=np.where(np.abs(p0 - y) <= c * y, 0.0, np.abs(p0 - y)).mean(),
        naive_MAPE=100 * (np.where(np.abs(p0 - y) <= c * y, 0.0, np.abs(p0 - y)) / y).mean(),
    )


@dataclass
class Windows:
    """Scoring windows, fixed by the data vintage (not by the run) so every run is cut the same way."""
    latest: pd.Timestamp       # latest month with an observed FEWS NET price
    prev: pd.Timestamp

    @classmethod
    def from_obs(cls, obs: pd.Series) -> "Windows":
        months = sorted(obs.index.get_level_values("date").unique())
        return cls(latest=months[-1], prev=months[-2])

    def cuts(self, pairs: pd.DataFrame) -> List[Tuple[str, pd.Series]]:
        t = pairs.target
        l2 = f"{self.prev:%b}-{self.latest:%b %Y}"
        return [
            ("All years", t.notna()),
            ("Last 24 months", t > self.latest - pd.DateOffset(months=24)),
            (l2, t.isin([self.prev, self.latest])),
            (f"{self.prev:%b %Y}", t == self.prev),
            (f"{self.latest:%b %Y}", t == self.latest),
        ]


def scorecard(pairs: pd.DataFrame, win: Windows, by_market: bool = False, cushion_pct: float = CUSHION_PCT) -> pd.DataFrame:
    rows = []
    groups = ["kind", "h"] + (["market"] if by_market else [])
    for keys, g in pairs.groupby(groups, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for name, m in win.cuts(g):
            if m.any():
                rows.append({**dict(zip(groups, keys)), "window": name,
                             **metrics(g.forecast[m], g.actual[m], g.origin_price[m], cushion_pct)})
    return pd.DataFrame(rows)


def diebold_mariano(pairs_a: pd.DataFrame, pairs_b: pd.DataFrame, h: int) -> float:
    """Two-sided p for equal absolute error. Loss differential averaged over markets per target month, then a
    Newey-West variance with lag h-1. Returns NaN when there are fewer than 8 target months (too few to say)."""
    d = (pairs_a.forecast - pairs_a.actual).abs().values - (pairs_b.forecast - pairs_b.actual).abs().values
    s = pd.Series(d, index=pairs_a.target.values).groupby(level=0).mean().sort_index()
    T = len(s)
    if T < 8:
        return float("nan")
    x = s.values - s.values.mean()
    var = (x @ x) / T
    for k in range(1, h):
        var += 2 * (1 - k / h) * (x[k:] @ x[:-k]) / T
    if var <= 0:
        return float("nan")
    z = s.values.mean() / math.sqrt(var / T)
    return math.erfc(abs(z) / math.sqrt(2))


def compare(a: pd.DataFrame, b: pd.DataFrame, win: Windows, cushion_pct: float = CUSHION_PCT) -> pd.DataFrame:
    """Run a against run b on identical scored pairs. Positive d_dir_pts / negative d_MAPE_pts mean a is better."""
    j = a.merge(b[KEY + ["forecast"]], on=KEY, suffixes=("", "_b"))
    rows = []
    for (kind, h), g in j.groupby(["kind", "h"]):
        gb = g.assign(forecast=g.forecast_b)
        for name, m in win.cuts(g):
            if not m.any():
                continue
            ma = metrics(g.forecast[m], g.actual[m], g.origin_price[m], cushion_pct)
            mb = metrics(gb.forecast[m], gb.actual[m], gb.origin_price[m], cushion_pct)
            rows.append(dict(kind=kind, h=h, window=name, n=ma["n"],
                             dir_right_a=ma["dir_right"], dir_right_b=mb["dir_right"],
                             dir_pct_a=ma["dir_pct"], dir_pct_b=mb["dir_pct"], d_dir_pts=ma["dir_pct"] - mb["dir_pct"],
                             MAPE_a=ma["MAPE"], MAPE_b=mb["MAPE"], d_MAPE_pts=ma["MAPE"] - mb["MAPE"],
                             MAE_a=ma["MAE"], MAE_b=mb["MAE"],
                             DM_p=diebold_mariano(g[m], gb[m], int(h))))
    return pd.DataFrame(rows)


def score_run(forecasts: pd.DataFrame, panel: pd.DataFrame, cushion_pct: float = CUSHION_PCT) -> Dict[str, object]:
    obs = observed_prices(panel)
    win = Windows.from_obs(obs)
    pairs, log = attach_actuals(load_forecasts(forecasts), obs)
    return dict(pairs=pairs, log=log, windows=win,
                scorecard=scorecard(pairs, win, cushion_pct=cushion_pct),
                per_market=scorecard(pairs, win, by_market=True, cushion_pct=cushion_pct))
