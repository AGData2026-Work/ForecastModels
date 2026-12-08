"""
GRU lookback ensemble (pack v7, 2026-11-17): the 3- and 6-month GRU forecast is the geometric mean of three GRUs that
differ only in lookback (6, 9 and 12 months of history); the 1-month forecast stays the production GRU (lookback 6).

Backtest (walk-forward files: h{1,3,6}/predictions_paired.csv and the per-seed h{1,3,6}/forecasts.csv):
    python src/gru_lookback_ensemble.py backtest \
        --runs outputs/d75_monthly_parity_pit outputs/d75_monthly_parity_pit_lb9 outputs/d75_monthly_parity_pit_lb12 \
        --out outputs/d75_monthly_parity_pit_lbens

Live (files from src/predict.py, columns market, origin, h, origin_price, forecast_price, ...):
    python src/gru_lookback_ensemble.py live \
        --files <lookback 6 file> <lookback 9 file> <lookback 12 file> --out <ensemble file>

The first run/file is the production GRU. For horizons not in --ensemble-horizons (default 3 6) its rows are used as
they are, and the other runs are not read. For ensembled horizons a row is kept only where every run has it; the
value is origin_price x exp(mean of the runs' log changes). Per seed (forecasts.csv), seed k of the ensemble combines
seed k of each run. Other columns (e.g. pred_sd) are the production run's.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def combine(frames: list[pd.DataFrame], value: str, key: list[str]) -> pd.DataFrame:
    e = frames[0].copy()
    logs = [np.log(e[value].to_numpy() / e["origin_price"].to_numpy())]
    for f in frames[1:]:
        m = e[key].merge(f[key + [value]], on=key, how="left")[value].to_numpy()
        logs.append(np.log(m / e["origin_price"].to_numpy()))
    L = np.vstack([np.asarray(x, dtype=float) for x in logs])
    ok = ~np.isnan(L).any(axis=0)
    e = e[ok].copy()
    e[value] = e["origin_price"].to_numpy() * np.exp(L[:, ok].mean(axis=0))
    return e


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["backtest", "live"])
    ap.add_argument("--runs", nargs="+", help="backtest: run directories holding h{h}/, production first")
    ap.add_argument("--files", nargs="+", help="live: predict.py output files, production first")
    ap.add_argument("--ensemble-horizons", type=int, nargs="+", default=[3, 6])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ens = set(a.ensemble_horizons)
    if a.mode == "backtest":
        for h in (1, 3, 6):
            d = Path(a.out) / f"h{h}"; d.mkdir(parents=True, exist_ok=True)
            runs = a.runs if h in ens else a.runs[:1]
            for name, value, key in (("predictions_paired.csv", "GRU", ["market", "origin", "h"]),
                                     ("forecasts.csv", "pred", ["market", "origin", "h", "seed"])):
                fr = [pd.read_csv(Path(r) / f"h{h}" / name, parse_dates=["origin"]) for r in runs]
                fr = [f[f.h == h] for f in fr]
                out = combine(fr, value, key).sort_values(key[-1:] + ["origin", "market"] if key[-1] == "seed" else ["origin", "market"])
                out.to_csv(d / name, index=False)
                print(f"h={h} {name}: {len(out)} rows from {len(runs)} run(s) -> {d / name}")
    else:
        fr = [pd.read_csv(f, parse_dates=["origin"]) for f in a.files]
        key = ["market", "origin", "h"]
        base = fr[0]
        parts = [base[~base.h.isin(ens)], combine([f[f.h.isin(ens)] for f in fr], "forecast_price", key)]
        out = pd.concat(parts, ignore_index=True).sort_values(["market", "h"]).reset_index(drop=True)
        out = out[base.columns]
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(a.out, index=False)
        print(f"{len(out)} rows -> {a.out}")


if __name__ == "__main__":
    main()
