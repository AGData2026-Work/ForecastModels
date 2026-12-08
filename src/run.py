"""
Walk-forward runner.

    python src/run.py --config configs/build3.yaml --kind GRU --convention unconditional
    python src/run.py --config configs/build3.yaml --kind GRU --convention conditional --smoke

GRU on build3.yaml is the production model (D-59); retired configs are in configs/_archive/.

Writes to outputs/<build>/<kind>_<convention>/:
    forecasts.csv          per-seed, per-origin, per-horizon predictions
    predictions_paired.csv  seed-aggregated, joined to panel_fe and naive
    paired_metrics.csv      headline table with vs-incumbent percentages
    metrics_by_market.csv
    seed_variance.csv
    change_control.json
    training_log.csv
    run_metadata.json
    cleaning_log.json       every drop, fill and skip, with counts
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))

from data import (Scaler, attach_checks, attach_fx_summary, attach_inflation_drift, attach_macro, attach_nowcast, attach_parity, build_grid_windows,
                  inflation_offsets, sequence_channel_names,
                  build_training_windows, flat_feature_names, load_grid, load_panel,
                  make_exog_point_in_time)
from check_regression import append_run_history
from metrics import (bias_metrics, change_control, diebold_mariano, paired_table, score_long)
from model import RecurrentForecaster, predict, save_checkpoint, train_one
from walkforward import (assign_to_cuts, chronological_split, recency_weights,
                         retrain_cuts)


def jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o.date())
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    return o


def recursive_windows(panel, served, nowcast: dict, up_names: dict, H, L, kw: dict):
    """--recursive-nowcast: windows for `served` with each origin month's prices replaced by our 1-month forecast of
    that month (made from the month before). The panel row is restored after each origin; nothing else changes."""
    Xs, Fs, metas, skips = [], [], [], []
    for o, g in served.groupby("origin"):
        o = pd.Timestamp(o)
        i = panel.pos.get(o)
        if i is None or i < 1:
            continue
        nc = nowcast.get(o, {})
        keep_p, keep_u = panel.price[i].copy(), panel.upstream[i].copy()
        panel.price[i] = np.array([nc.get(m, np.nan) for m in panel.markets])
        panel.upstream[i] = np.array([nc.get(up_names.get(m), np.nan) if isinstance(up_names.get(m), str) else np.nan
                                      for m in panel.markets])
        try:
            g2 = g.copy()
            g2["origin_price"] = [nc.get(m, np.nan) for m in g2["market"]]
            X, F, _, md, sk = build_grid_windows(panel, g2, H, L, **kw)
        finally:
            panel.price[i], panel.upstream[i] = keep_p, keep_u
        if len(md):
            md["last_real_price"] = [float(panel.price[i - 1, panel.midx[m]]) for m in md["market"]]
            md["upstream_nowcast_missing"] = [bool(isinstance(up_names.get(m), str) and up_names.get(m) not in nc)
                                              for m in md["market"]]
            Xs.append(X), Fs.append(F), metas.append(md)
        if len(sk):
            skips.append(sk.assign(recursive=True))
    if not Xs:
        return None, pd.concat(skips) if skips else pd.DataFrame()
    return (np.concatenate(Xs), np.concatenate(Fs), pd.concat(metas, ignore_index=True)), \
        (pd.concat(skips) if skips else pd.DataFrame())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--kind", required=True, choices=["RNN", "GRU"])
    ap.add_argument("--convention", required=True,
                    choices=["unconditional", "conditional", "conditional_exog",
                            "forecast_drivers"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="3 cuts, 1 seed, 4 epochs: pipeline check, not a result")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--hidden", type=int, default=None)
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--history", default="outputs/run_history.csv",
                    help="append-only log of MAE per (build, model, convention, h), "
                         "one row per real (non-smoke) run, read by check_regression.py")
    ap.add_argument("--save-latest-cut-models", action="store_true",
                    help="persist each seed's trained model + scaler for the most "
                         "recent retrain cut only (overwrites any prior cut's save "
                         "in this run's output dir); off by default, zero effect "
                         "on any existing invocation")
    ap.add_argument("--panel", default=None, help="override data.panel from the config")
    ap.add_argument("--baseline", default=None,
                    help="override data.baseline_forecasts from the config")
    ap.add_argument("--cuts", nargs="+", default=None,
                    help="override the retrain cut dates (YYYY-MM-DD). Default: every "
                         "retrain_every_weeks from the first grid origin, as before. Used to fit "
                         "once at a fixed date for an out-of-sample test")
    ap.add_argument("--serving-cut", default=None,
                    help="YYYY-MM-DD, with --save-latest-cut-models: also fit one cut at this date for live forecasting "
                         "even though no scored origin falls on or after it yet (e.g. cut 2026-09-01 while Sep's "
                         "1-month actual is unpublished). It uses only windows whose last target is before the cut, "
                         "scores nothing and saves its checkpoints as the latest cut. Every other cut is unchanged.")
    ap.add_argument("--require-horizons", type=int, nargs="+", default=None,
                    help="only these horizons (a subset of --config's protocol.horizons) "
                         "must have a real actual for an origin to be scored; others may "
                         "be absent (their target hasn't happened yet). Omit for today's "
                         "behaviour: every horizon required, unchanged.")
    ap.add_argument("--recursive-nowcast", default=None,
                    help="release-lag check (2026-11-09): a 1-month predictions_paired.csv. For every scored origin o, also "
                         "forecast with month o's own price unpublished: each market's price at o (and its upstream "
                         "market's) is replaced by the 1-month forecast made from o-1 in that file, the window rebuilt "
                         "and the forecast converted from that price. Training is unchanged. Writes "
                         "predictions_recursive.csv (seed-level) next to the usual outputs")
    a = ap.parse_args()
    run_start = time.monotonic()

    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.panel:
        cfg["data"]["panel"] = a.panel
    if a.baseline:
        cfg["data"]["baseline_forecasts"] = a.baseline
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = torch.device(a.device)

    H = cfg["protocol"]["horizons"]
    # range experiment (2026-11-03): training.bin_edges_pct {h: [edges as fractions]} turns the GRU into a bin
    # classifier (src/model.py train_one n_bins). Absent from every production config.
    bin_edges = cfg["training"].get("bin_edges_pct")
    n_bins = 0
    if bin_edges:
        bin_edges = {int(k): [float(e) for e in v] for k, v in bin_edges.items()}
        n_bins = len(next(iter(bin_edges.values()))) + 1
        assert all(len(v) + 1 == n_bins for v in bin_edges.values()) and set(bin_edges) == set(H)

        def bin_labels(y):
            lab = np.full(y.shape, -1, dtype=np.int64)
            for hi, h in enumerate(H):
                ok = np.isfinite(y[:, hi])
                lab[ok, hi] = np.digitize(np.expm1(y[ok, hi]), bin_edges[h])
            return lab
    max_h = max(H)
    L = cfg["model"]["lookback"]
    use_lag52 = bool(cfg["features"]["explicit_lag52"])
    use_realised = a.convention in ("conditional", "conditional_exog", "forecast_drivers")
    realised_upstream = a.convention in ("conditional", "forecast_drivers")
    driver_source = "forecast" if a.convention == "forecast_drivers" else "realised"
    seeds = a.seeds or cfg["training"]["seeds"]
    hidden = a.hidden or cfg["model"]["hidden"]
    if a.smoke:
        seeds = seeds[:1]

    default_out = f"outputs/{cfg['build']['name']}/{a.kind}_{a.convention}"
    if a.smoke:
        default_out += "_smoke"
    out = Path(a.out or default_out)
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- data ----------------
    # Monthly-cadence experiment: data.frequency "MS" reads the monthly panel and
    # treats every *_weeks setting below as a number of steps (months). Weekly is
    # the default and behaves exactly as before.
    freq = cfg["data"].get("frequency", "W")
    nowcast, up_names = {}, {}
    if a.recursive_nowcast:
        _n = pd.read_csv(a.recursive_nowcast, parse_dates=["origin"]).query("h == 1")
        _col = a.kind if a.kind in _n.columns else "GRU"
        for _r in _n.itertuples():
            nowcast.setdefault(pd.Timestamp(_r.origin) + pd.DateOffset(months=1), {})[_r.market] = float(getattr(_r, _col))
        up_names = pd.read_parquet(cfg["data"].get("panel") if not a.panel else a.panel).groupby("market")["upstream_market"].first().to_dict()
    rec_rows = []
    panel = load_panel(cfg["data"]["panel"],
                       rainfall_scheme=cfg["features"]["climate_scheme"],
                       fourier_k=cfg["features"]["fourier_k"],
                       interp_limit=cfg["data"]["price_interp_limit_weeks"],
                       frequency=freq)
    if cfg["data"].get("point_in_time_exog", False):
        # Leakage audit 2026-10-05: diesel, rainfall and NDVI as published at each date.
        make_exog_point_in_time(panel, cfg["data"]["panel"])
        print("point-in-time exogenous inputs:", panel.log["point_in_time_exog"])
    use_macro = bool(cfg["features"].get("use_macro", False))
    if use_macro:
        # Lags in calendar months, point-in-time. Weekly defaults (1, 2): a week only
        # knows last month's FX average and the inflation figure from two months back.
        # A monthly origin is the END of month o, so it knows month o's FX (lag 0) and
        # month o-1's inflation (lag 1); set in the monthly config.
        attach_macro(panel, cfg["data"]["fx_rate_path"], cfg["data"]["inflation_path"],
                     fx_lag_months=cfg["data"].get("fx_lag_months", 1),
                     inflation_lag_months=cfg["data"].get("inflation_lag_months", 2))
    use_fx_summary = bool(cfg["features"].get("fx_summary", False))
    if use_fx_summary:
        # FX restructuring option 2: bounded flat summaries, same lag convention as above.
        attach_fx_summary(panel, cfg["data"]["fx_rate_path"], cfg["data"]["inflation_path"],
                          fx_lag_months=cfg["data"].get("fx_lag_months", 1),
                          inflation_lag_months=cfg["data"].get("inflation_lag_months", 2),
                          keep=cfg["features"].get("fx_summary_subset"),
                          fx_daily_path=cfg["data"].get("fx_daily_path"),
                          origin_is_month_end=(freq == "MS"),
                          monthly_cutoff_day=cfg["data"].get("fx_monthly_cutoff_day"),
                          monthly_cutoff_months=cfg["data"].get("fx_monthly_cutoff_months", 1),
                          fx_column=cfg["data"].get("fx_rate_column", "Official Exchange Rate"))
    if cfg["features"].get("parity_path"):
        # D-75: log(market price / import parity) at the origin, appended last to the flat features.
        attach_parity(panel, cfg["features"]["parity_path"])
    if cfg["features"].get("nowcast_path"):
        # idea 1 (2026-10-19): early-month source price change, appended after the parity gap.
        attach_nowcast(panel, cfg["features"]["nowcast_path"])
    # checks (2026-10-21): diesel off, duty-gated parity gap, extra per-market flat features; all off by default.
    attach_checks(panel, cfg["features"])
    if cfg["training"].get("real_target", False):
        # D-73: train on price changes net of expected (food) inflation; forecasts add it back.
        attach_inflation_drift(panel, cfg["data"]["inflation_path"],
                               lag_months=cfg["data"].get("inflation_lag_months", 2))
    grid, glog = load_grid(cfg["data"]["baseline_forecasts"], H,
                           drop_targets=cfg["data"]["drop_target_dates"],
                           require_horizons=a.require_horizons)

    scored = glog["markets"]
    if cfg["data"]["train_markets"] == "all_in_panel":
        train_mkts = panel.markets
    else:
        train_mkts = scored
    train_ids = [panel.midx[m] for m in train_mkts]

    cuts = retrain_cuts(grid["origin"], cfg["training"]["retrain_every_weeks"], freq)
    if a.cuts:
        cuts = [pd.Timestamp(c) for c in a.cuts]
        if min(cuts) > grid["origin"].min():
            raise SystemExit(f"--cuts must start on or before the first origin {grid['origin'].min().date()}")
    serving_cut = pd.Timestamp(a.serving_cut) if a.serving_cut else None
    if serving_cut is not None:
        if not a.save_latest_cut_models:
            raise SystemExit("--serving-cut needs --save-latest-cut-models")
        if serving_cut <= max(cuts):
            raise SystemExit(f"--serving-cut {serving_cut.date()} must be after the last scheduled cut {max(cuts).date()}")
        if serving_cut <= grid["origin"].max():
            raise SystemExit("--serving-cut must be after the last scored origin; use the normal cut schedule instead")
    grid = grid.assign(cut=assign_to_cuts(grid, cuts))
    if serving_cut is not None:
        cuts = list(cuts) + [serving_cut]
    if a.smoke:
        keep_cuts = sorted(grid["cut"].unique())[:3]
        grid = grid[grid["cut"].isin(keep_cuts)]
        cuts = list(keep_cuts)

    print(f"build={cfg['build']['name']} kind={a.kind} convention={a.convention}")
    print(f"panel {panel.log['n_weeks']}w x {panel.log['n_markets']}m "
          f"({panel.log['first_week']} -> {panel.log['last_week']})")
    print(f"grid  {len(grid)} market-origin pairs, {grid['origin'].nunique()} distinct origins, "
          f"{len(scored)} scored markets")
    print(f"train on {len(train_mkts)} markets; {len(cuts)} retrain cuts "
          f"every {cfg['training']['retrain_every_weeks']}w")

    rows, tlog, skips, splits, epoch_rows = [], [], [], [], []
    T = lambda x: torch.tensor(np.asarray(x, dtype=np.float32), device=dev)
    I = lambda x: torch.tensor(np.asarray(x), dtype=torch.long, device=dev)

    for ci, cut in enumerate(cuts):
        served = grid[grid["cut"] == cut]
        serving_only = serving_cut is not None and pd.Timestamp(cut) == serving_cut
        if not len(served) and not serving_only:
            continue
        cut_i = panel.pos.get(pd.Timestamp(cut))
        if cut_i is None:
            continue

        Xtr_all, Ftr_all, ytr_all, mtr_all = build_training_windows(
            panel, H, L, origin_max_idx=cut_i - 1, train_market_ids=train_ids,
            use_lag52=use_lag52, use_realised_drivers=use_realised,
            realised_upstream=realised_upstream, driver_source=driver_source,
            use_macro=use_macro, use_fx_summary=use_fx_summary,
            partial_targets=bool(cfg["training"].get("partial_targets", False)),
        )
        if len(Xtr_all) < cfg["training"]["min_train_windows"]:
            skips.append(dict(cut=cut, reason="too_few_training_windows",
                              n=len(Xtr_all)))
            continue

        tr_i, va_i, slog = chronological_split(
            mtr_all, cfg["training"]["val_fraction"],
            cfg["training"]["purge_weeks"], cfg["training"]["min_train_windows"], freq)
        slog.update(cut=cut)
        splits.append(slog)

        Xtr, Ftr, ytr = Xtr_all[tr_i], Ftr_all[tr_i], ytr_all[tr_i]
        Xva, Fva, yva = Xtr_all[va_i], Ftr_all[va_i], ytr_all[va_i]
        p_drop = float(cfg["features"].get("extra_flat_dropout", 0.0))
        if p_drop and panel.extra_flat is not None:
            # check (2026-10-21): hide the extra block (signal and mask -> 0, i.e. "missing") on a random share of
            # TRAINING rows only, so the model learns a fallback for months without the signal. Fixed per cut.
            k = panel.extra_flat.shape[2]
            hide = np.random.default_rng(ci).random(len(Ftr)) < p_drop
            Ftr = Ftr.copy()
            Ftr[hide, -k:] = 0.0
        idtr = mtr_all["market_id"].values[tr_i]
        idva = mtr_all["market_id"].values[va_i]

        sc = Scaler().fit(Xtr, Ftr, ytr if cfg["training"]["scale_targets"] and not bin_edges else None)
        Xtr_s, Ftr_s = sc.transform(Xtr, Ftr)
        Xva_s, Fva_s = sc.transform(Xva, Fva)
        ytr_s, yva_s = sc.y_forward(ytr), sc.y_forward(yva)
        if bin_edges:                                      # bin labels of each horizon's % change; -1 = missing
            ytr_s, yva_s = bin_labels(ytr), bin_labels(yva)

        w = recency_weights(mtr_all["origin"].values[tr_i],
                            cfg["training"]["recency_half_life_weeks"])
        if cfg["training"].get("direction_balance", False):
            # D-73: rising and falling windows weigh the same in total. A window's direction is
            # the sign of its mean target (net of expected inflation when real_target is on).
            up = np.nanmean(ytr, axis=1) > 0
            n_up, n_dn = int(up.sum()), int((~up).sum())
            if n_up and n_dn:
                w = w * np.where(up, len(up) / (2.0 * n_up), len(up) / (2.0 * n_dn))
            slog.update(direction_balance_up=n_up, direction_balance_down=n_dn)

        if serving_only:
            mte, sk = pd.DataFrame(), pd.DataFrame()
        else:
            Xte, Fte, yte, mte, sk = build_grid_windows(
                panel, served, H, L, use_lag52=use_lag52, use_realised_drivers=use_realised,
                realised_upstream=realised_upstream, driver_source=driver_source,
                require_horizons=a.require_horizons, use_macro=use_macro,
                use_fx_summary=use_fx_summary)
        if len(sk):
            sk = sk.assign(cut=cut)
            skips.extend(sk.to_dict("records"))
        if not len(mte) and not serving_only:
            continue
        if not serving_only:
            Xte_s, Fte_s = sc.transform(Xte, Fte)
        rec = None
        if a.recursive_nowcast and not serving_only:
            rec, rsk = recursive_windows(panel, served, nowcast, up_names, H, L, dict(
                use_lag52=use_lag52, use_realised_drivers=use_realised, realised_upstream=realised_upstream,
                driver_source=driver_source, require_horizons=a.require_horizons, use_macro=use_macro,
                use_fx_summary=use_fx_summary))
            if len(rsk):
                skips.extend(rsk.assign(cut=cut).to_dict("records"))
            if rec is not None:
                rec = sc.transform(rec[0], rec[1]) + (rec[2],)

        if a.save_latest_cut_models:
            # Only the most recent cut's models are ever kept on disk: the
            # previous cut's directory (if any) is removed before this one
            # is written, so a full run doesn't accumulate 35 cuts x 7
            # seeds of checkpoints by default (D-63).
            models_dir = out / "models"
            if models_dir.exists():
                shutil.rmtree(models_dir)
            cut_dir = models_dir / f"cut_{pd.Timestamp(cut).date()}"
            cut_dir.mkdir(parents=True, exist_ok=True)

        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            net = RecurrentForecaster(
                a.kind, Xtr.shape[-1], len(panel.markets), len(H) * (n_bins or 1),
                n_flat=Ftr.shape[1], hidden=hidden,
                emb=cfg["model"]["market_embedding_dim"],
                dropout=cfg["model"]["head_dropout"],
                input_dropout=cfg["model"]["input_dropout"],
                num_layers=cfg["model"].get("num_layers", 1),
            ).to(dev)
            Y = I if bin_edges else T
            net, info = train_one(
                net, T(Xtr_s), T(Ftr_s), I(idtr), Y(ytr_s), T(w),
                T(Xva_s), T(Fva_s), I(idva), Y(yva_s),
                epochs=4 if a.smoke else cfg["training"]["epochs"],
                batch=cfg["training"]["batch_size"],
                lr=cfg["training"]["lr"],
                patience=cfg["training"]["patience"],
                clip=cfg["training"]["grad_clip"],
                weight_decay=cfg["training"]["weight_decay"],
                lr_schedule=cfg["training"]["lr_schedule"],
                huber_delta=cfg["training"]["huber_delta"],
                n_bins=n_bins,
            )
            if a.save_latest_cut_models:
                save_checkpoint(net, sc, cut_dir / f"seed_{seed}.pt", meta={
                    "build": cfg["build"]["name"], "kind": a.kind,
                    "convention": a.convention, "cut": str(pd.Timestamp(cut).date()),
                    "seed": seed, "hidden": hidden, "n_channels": Xtr.shape[-1],
                    "n_flat": Ftr.shape[1], "n_markets": len(panel.markets),
                    "n_horizons": len(H), "markets": panel.markets,
                    "num_layers": cfg["model"].get("num_layers", 1),
                    "market_embedding_dim": cfg["model"]["market_embedding_dim"],
                })
            hist = info.pop("history", [])
            if serving_only:                               # live-forecast cut: trained and saved, nothing to score
                epoch_rows.extend(dict(cut=cut, seed=seed, **h) for h in hist)
                info.update(cut=cut, seed=seed, n_params=net.n_params(), n_served=0,
                            purge_applied=slog["purge_weeks_applied"], serving_cut=True)
                tlog.append(info)
                continue
            if bin_edges:
                logits = predict(net, T(Xte_s), T(Fte_s), I(mte["market_id"].values)).reshape(len(mte), len(H), n_bins)
                prob = np.exp(logits - logits.max(axis=2, keepdims=True))
                prob /= prob.sum(axis=2, keepdims=True)
                epoch_rows.extend(dict(cut=cut, seed=seed, **h) for h in hist)
                info.update(cut=cut, seed=seed, n_params=net.n_params(), n_served=len(mte),
                            purge_applied=slog["purge_weeks_applied"])
                tlog.append(info)
                for r in range(len(mte)):
                    for hi, h in enumerate(H):
                        actual_h = mte[f"actual_h{h}"].iloc[r]
                        if pd.isna(actual_h):
                            continue
                        rows.append(dict(seed=seed, origin=mte["origin"].iloc[r], market=mte["market"].iloc[r], h=h,
                                         origin_price=float(mte["origin_price"].iloc[r]), actual=float(actual_h),
                                         **{f"p{k}": float(prob[r, hi, k]) for k in range(n_bins)}))
                continue
            yhat = sc.y_inverse(predict(net, T(Xte_s), T(Fte_s),
                                        I(mte["market_id"].values)))
            epoch_rows.extend(dict(cut=cut, seed=seed, **h) for h in hist)
            info.update(cut=cut, seed=seed, n_params=net.n_params(),
                        n_served=len(mte), purge_applied=slog["purge_weeks_applied"])
            tlog.append(info)
            for r in range(len(mte)):
                p0 = float(mte["origin_price"].iloc[r])
                off = inflation_offsets(panel, panel.pos[pd.Timestamp(mte["origin"].iloc[r])], H)
                for hi, h in enumerate(H):
                    actual_h = mte[f"actual_h{h}"].iloc[r]
                    if pd.isna(actual_h):
                        # require_horizons let this origin through without every
                        # horizon's actual existing yet (e.g. h=26's target hasn't
                        # happened). The model still predicts it -- nothing to
                        # score it against, so don't manufacture a row: an
                        # actual=NaN row here would poison this horizon's MAE
                        # for every OTHER origin too (mae() does not skip NaN).
                        continue
                    rows.append(dict(
                        model=a.kind, build=cfg["build"]["name"],
                        convention=a.convention, seed=seed,
                        origin=mte["origin"].iloc[r], market=mte["market"].iloc[r],
                        h=h, origin_price=p0,
                        actual=float(actual_h),
                        pred=float(p0 * np.exp(yhat[r, hi] + off[hi])),
                        panel_fe=float(mte[f"panel_fe_h{h}"].iloc[r]),
                        naive=float(mte[f"naive_h{h}"].iloc[r])))
            if rec is not None:
                Xr, Fr, mr = rec
                yr = sc.y_inverse(predict(net, T(Xr), T(Fr), I(mr["market_id"].values)))
                for r in range(len(mr)):
                    p0 = float(mr["origin_price"].iloc[r])
                    off = inflation_offsets(panel, panel.pos[pd.Timestamp(mr["origin"].iloc[r])], H)
                    for hi, h in enumerate(H):
                        actual_h = mr[f"actual_h{h}"].iloc[r]
                        if pd.isna(actual_h):
                            continue
                        rec_rows.append(dict(seed=seed, origin=mr["origin"].iloc[r], market=mr["market"].iloc[r], h=h,
                                             nowcast_origin_price=p0, last_real_price=float(mr["last_real_price"].iloc[r]),
                                             upstream_nowcast_missing=bool(mr["upstream_nowcast_missing"].iloc[r]),
                                             actual=float(actual_h), pred=float(p0 * np.exp(yr[r, hi] + off[hi]))))
        print(f"  cut {ci+1}/{len(cuts)} {pd.Timestamp(cut).date()} "
              f"train={len(Xtr)} val={len(Xva)} purge={slog['purge_weeks_applied']}w "
              f"serves={len(mte)} params={net.n_params()}")

    if not rows:
        raise SystemExit("no forecasts produced; check the config paths")

    if bin_edges:                                          # range experiment: bin probabilities only, no point scores
        pd.DataFrame(rows).to_csv(out / "forecasts_bins.csv", index=False)
        pd.DataFrame(tlog).to_csv(out / "training_log.csv", index=False)
        pd.DataFrame(splits).to_csv(out / "split_log.csv", index=False)
        pd.DataFrame(epoch_rows).to_csv(out / "epoch_log.csv", index=False)
        (out / "run_metadata.json").write_text(json.dumps(jsonable(dict(
            build=cfg["build"]["name"], kind=a.kind, convention=a.convention, smoke=a.smoke, horizons=H,
            bin_edges_pct=bin_edges, seeds=seeds, hidden=hidden, n_retrain_cuts=len(cuts),
            require_horizons=a.require_horizons, config=cfg)), indent=2))
        print(f"wrote {out / 'forecasts_bins.csv'} ({len(rows)} rows)")
        return

    fc = pd.DataFrame(rows)
    fc.to_csv(out / "forecasts.csv", index=False)
    if a.recursive_nowcast:
        pd.DataFrame(rec_rows).to_csv(out / "predictions_recursive.csv", index=False)
    pd.DataFrame(tlog).to_csv(out / "training_log.csv", index=False)
    pd.DataFrame(splits).to_csv(out / "split_log.csv", index=False)
    pd.DataFrame(epoch_rows).to_csv(out / "epoch_log.csv", index=False)

    agg = cfg["training"]["seed_aggregation"]
    g = fc.groupby(["origin", "market", "h"], as_index=False).agg(
        actual=("actual", "first"), origin_price=("origin_price", "first"),
        panel_fe=("panel_fe", "first"), naive=("naive", "first"),
        pred=("pred", "median" if agg == "median" else "mean"),
        pred_sd=("pred", "std"))
    g = g.rename(columns={"pred": a.kind})
    g.to_csv(out / "predictions_paired.csv", index=False)

    paired = paired_table(g, a.kind)
    paired.to_csv(out / "paired_metrics.csv", index=False)
    bias_metrics(g, a.kind).to_csv(out / "bias_metrics.csv", index=False)  # D-73
    if not a.smoke:
        append_run_history(Path(a.history), cfg["build"]["name"], a.kind,
                           a.convention, paired)

    dm = []
    for h in H:
        # sorted by (market, origin) so each market's rows stay in chronological
        # order together -- the DM overlap correction below is only valid within
        # one time-ordered series, not across the panel's 15 pooled markets.
        s = g[g.h == h].sort_values(["market", "origin"])
        for ref in ("panel_fe", "naive"):
            d = diebold_mariano(s["actual"], s[a.kind], s[ref], h, groups=s["market"].values)
            d.update(h=h, vs=ref)
            dm.append(d)
    pd.DataFrame(dm).to_csv(out / "diebold_mariano.csv", index=False)

    score_long(g, [a.kind, "panel_fe", "naive"], ["market", "h"]).to_csv(
        out / "metrics_by_market.csv", index=False)
    score_long(fc.rename(columns={"pred": a.kind}), [a.kind], ["seed", "h"]).to_csv(
        out / "seed_variance.csv", index=False)

    cc = change_control(paired, cfg["protocol"]["gate_horizons"],
                        cfg["protocol"]["gate_threshold_pct"])
    (out / "change_control.json").write_text(json.dumps(jsonable(cc), indent=2))

    n_flat = int(Ftr.shape[1])
    wall_seconds = time.monotonic() - run_start
    (out / "run_metadata.json").write_text(json.dumps(jsonable(dict(
        build=cfg["build"]["name"], build_note=cfg["build"]["note"],
        kind=a.kind, convention=a.convention, smoke=a.smoke,
        wall_seconds=round(wall_seconds, 1),
        horizons=H, gate_horizons=cfg["protocol"]["gate_horizons"],
        lookback=L, hidden=hidden, seeds=seeds, n_params=int(net.n_params()),
        param_breakdown=net.param_breakdown(),
        sequence_channels=sequence_channel_names(use_macro),
        n_flat_features=n_flat,
        flat_feature_names=flat_feature_names(H, use_lag52, use_realised, realised_upstream,
                                              driver_source, use_fx_summary,
                                              panel.fx_summary_names) + (["parity_gap"] if panel.parity is not None and panel.parity_duty_free is None else [])
                                              + (["parity_gap_duty_free", "duty_free"] if panel.parity_duty_free is not None else [])
                                              + (["nowcast_early_month", "nowcast_mask"] if panel.nowcast is not None else [])
                                              + (panel.extra_flat_names or []),
        train_markets=train_mkts, scored_markets=scored,
        n_retrain_cuts=len(cuts), retrain_every_weeks=cfg["training"]["retrain_every_weeks"],
        config=cfg, panel_log=panel.log, grid_log=glog,
    )), indent=2))

    if not a.smoke:
        time_log_path = Path("outputs/training_time_log.csv")
        time_row = pd.DataFrame([dict(
            timestamp=pd.Timestamp.now().isoformat(), build=cfg["build"]["name"],
            kind=a.kind, convention=a.convention, n_retrain_cuts=len(cuts),
            n_seeds=len(seeds), hidden=hidden, n_params=int(net.n_params()),
            device=a.device, wall_seconds=round(wall_seconds, 1))])
        if time_log_path.exists():
            time_row = pd.concat([pd.read_csv(time_log_path), time_row], ignore_index=True)
        time_log_path.parent.mkdir(parents=True, exist_ok=True)
        time_row.to_csv(time_log_path, index=False)

    (out / "cleaning_log.json").write_text(json.dumps(jsonable(dict(
        price_cells_interpolated=panel.log["price_cells_interpolated"],
        price_interp_limit_weeks=panel.log["interp_limit_weeks"],
        full_panel_outage_weeks=panel.log["full_panel_outage_weeks"],
        grid_rows_dropped_by_target_filter=glog["dropped_by_date_filter"],
        grid_dropped_target_dates=glog["dropped_target_dates"],
        grid_rows_dropped_incomplete_horizons=glog["dropped_incomplete_horizon_set"],
        windows_skipped=skips,
        n_windows_skipped=len(skips),
        scored_pairs_per_horizon=int(len(g) / len(H)),
        expected_pairs_per_horizon=glog["n_market_origin_pairs"],
    )), indent=2))

    print("\n" + paired.round(2).to_string(index=False))
    print("\nchange control:", cc["verdict"])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
