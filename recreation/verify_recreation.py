"""
Recreate the FEWSNET production forecast (D-78 joint forecast, pack v8.1: D-81, D-82, D-83) from this pack and check every stage against the
expected outputs in recreation/expected/. Run from the pack root:

    python recreation/verify_recreation.py

Stages (each prints PASS or FAIL with the largest difference):
  1  unit tests (pytest)
  2  gap-filled price panel rebuilt from sources/ equals sources/20261111_FEWSNET_Maize_Monthly_GapFilled_Panel_v15_...xlsx
     (FEWS NET export with the revised Jul/Aug 2026, Sep and Oct 2026 published values, Oct 2026 stand-ins for Giwa and
     Saminaka only)
  3  monthly panel and evaluation grid rebuilt from that panel (through Oct 2026, weekly drivers
     data/panel_weekly_oos2026_fewsdiesel_v20261106.parquet) equal data/panel_monthly_gapfilled_pit.parquet and
     data/monthly_grid_gapfilled_pit.parquet
  4  GRU live forecast from the three shipped serving models (cut 2026-09-01; lookback 6, 9 and 12), from Oct 2026:
     (a) lookback 6 (production) equals expected/gru_predictions_2026-11-11_origin2026-10.csv, (b, c) lookback 9 and 12
     equal expected/gru_predictions_lb{9,12}_2026-11-17_origin2026-10.csv, (d) their lookback ensemble (1 month: lookback
     6; 3 and 6 months: geometric mean of the three) equals expected/gru_predictions_lbens_2026-11-17_origin2026-10.csv;
     (e) the ensemble backtest rebuilt from the three shipped backtests equals outputs/d75_monthly_parity_pit_lbens/
  5  Inflation Adjusted forecasts (analyst's code with the pack v7 options: 13-month moving-average seasonal index at 1
     and 3 months, previous-harvest-fall signal at 6 months; and the pack v8 signals: fertiliser cost, farmer holding,
     land-border closure flag at 6 months; as published, from the CSV inputs in data/analyst_inputs/ and the two v8 files
     in data/external/; no workbook) equal expected/analyst_forecasts.csv
  6  joint live forecast (ensemble GRU; analyst weights 0.75 / 0.50 / 0.25, D-83) with 80% / 90% ranges (own-market misses
     at 1 month, D-80; every market from Oct, no fallback): (a) the internal file equals
     expected/joint_predictions_2026-11-30_internal.csv, (b) the delivered client file equals
     expected/joint_predictions_2026-11-30_client.csv
  7  backtest and production checks (D-45, direction, ranges; weights 0.75 / 0.50 / 0.25) equal the expected CSVs
  8  look-ahead truncation test of the analyst's code, both v8 runs: identical forecasts at 8 origins (about 2 minutes)
  9  the monthly input update from sources (src/analyst_inputs_update.py), Jul-Oct 2026 (the months written for this
     forecast): (a) its comparison with the shipped inputs equals expected/analyst_inputs_update_check_2026-07_2026-10.csv
     (every cell equal); (b) rewriting those three months from the sources into a copy of the inputs and rerunning the
     model reproduces expected/analyst_forecasts.csv
  10 weekly drivers (rainfall, NDVI, FEWS NET diesel) rebuilt from the HDX extracts and the FEWS NET monthly rows with
     src/climate_refresh.py and tools/climate/src/climate_assignment.py, on a copy of tools/climate/, equal
     data/panel_weekly_oos2026_fewsdiesel_v20261106.parquet
Writes nothing outside recreation/verify_out/, data/*_verify.* and outputs/; never edits shipped inputs.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "recreation" / "expected"
OUT = ROOT / "recreation" / "verify_out"
PY = sys.executable
RTOL = 1e-5
results = []
PANEL = "20261111_FEWSNET_Maize_Monthly_GapFilled_Panel_v15_OctFEWSNET.xlsx"
PANEL_ARGS = ["--extra-2026", "sources/20261106_Kasuwa_WhiteMaize_Collector_2025-12_2026-10_v1_rebuilt.xlsx", "--through", "2026-10",
              "--afex-maize", "sources/20261030_AFEX_Maize_Observed_AllMarkets_v3.xlsx",
              "--afex-chat", "sources/20261106_AFEX_Chat_OldCropOverrides_Maize_Monthly_v1.csv", "--extra-standins",
              "--fews-monthly-extra", "sources/20261111_FEWSNET_API_Nigeria_WhiteWholesale_Monthly_2026-09_2026-10_v1.csv",
              "--fews-weekly-feed", "sources/20261104_FEWSNET_WeeklyFeed_Monthly_v1.csv",
              "--fews-export", "sources/20261106_FEWSNET_API_Nigeria_MarketPrices_2003-10_2026-08_v3.xlsx"]


def run(args: list[str]) -> None:
    r = subprocess.run([PY] + args, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")


def compare(name: str, got: pd.DataFrame, exp: pd.DataFrame, keys: list[str] | None = None) -> None:
    try:
        if keys:
            got, exp = got.sort_values(keys).reset_index(drop=True), exp.sort_values(keys).reset_index(drop=True)
        assert list(got.columns) == list(exp.columns), f"columns differ: {list(got.columns)} vs {list(exp.columns)}"
        assert len(got) == len(exp), f"rows differ: {len(got)} vs {len(exp)}"
        worst = 0.0
        for c in exp.columns:
            g, e = got[c], exp[c]
            num = lambda x: pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x)
            if num(e) and num(g):
                both = g.notna() & e.notna()
                assert (g.isna() == e.isna()).all(), f"missing values differ in {c}"
                rel = (np.abs(g[both] - e[both]) / np.maximum(np.abs(e[both]), 1e-9)).max() if both.any() else 0.0
                worst = max(worst, float(rel))
                assert rel <= RTOL, f"{c}: relative difference {rel:.2e}"
            else:
                assert (g.astype(str) == e.astype(str)).all(), f"values differ in {c}"
        results.append((name, "PASS", f"max relative difference {worst:.1e}"))
    except AssertionError as err:
        results.append((name, "FAIL", str(err)))


def step(name, fn):
    try:
        fn()
    except Exception as err:                                            # noqa: BLE001
        results.append((name, "FAIL", str(err)[:500]))
    print(f"{results[-1][1]:4s}  {name}  ({results[-1][2]})", flush=True)


def s1():
    r = subprocess.run([PY, "-m", "pytest", "-q", "tests/"], cwd=ROOT, capture_output=True, text=True)
    results.append(("1 unit tests", "PASS" if r.returncode == 0 else "FAIL", r.stdout.strip().splitlines()[-1]))


def s2():
    OUT.mkdir(parents=True, exist_ok=True)
    run(["src/build_gapfilled_panel.py", "--dl", "sources", "--out", str(OUT / "rebuilt_panel_v15.xlsx"), *PANEL_ARGS])
    compare("2 gap-filled panel from sources", pd.read_excel(OUT / "rebuilt_panel_v15.xlsx", "Long_panel"),
            pd.read_excel(ROOT / "sources" / PANEL, "Long_panel"))


def s3():
    run(["src/build_monthly_gapfilled.py", "--filled", "sources/" + PANEL, "--published", "--last-month", "2026-10",
         "--weekly-drivers", "data/panel_weekly_oos2026_fewsdiesel_v20261106.parquet", "--suffix", "_pit_verify"])
    compare("3a monthly panel", pd.read_parquet(ROOT / "data/panel_monthly_gapfilled_pit_verify.parquet"),
            pd.read_parquet(ROOT / "data/panel_monthly_gapfilled_pit.parquet"))
    compare("3b evaluation grid", pd.read_parquet(ROOT / "data/monthly_grid_gapfilled_pit_verify.parquet"),
            pd.read_parquet(ROOT / "data/monthly_grid_gapfilled_pit.parquet"))


def _predict(run_dir: str) -> Path:
    pred_dir = ROOT / run_dir / "predictions"
    run(["src/predict.py", "--run-dir", run_dir, "--max-staleness-months", "1200"])
    return max(pred_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime)   # predict.py writes <run date>.csv


def s4():
    OUT.mkdir(parents=True, exist_ok=True)
    files = []
    for tag, run_dir, exp in (("4a GRU live forecast, lookback 6 (production)", "outputs/production_monthly_parity_serving", "gru_predictions_2026-11-11_origin2026-10.csv"),
                              ("4b GRU live forecast, lookback 9", "outputs/production_monthly_parity_serving_lb9", "gru_predictions_lb9_2026-11-17_origin2026-10.csv"),
                              ("4c GRU live forecast, lookback 12", "outputs/production_monthly_parity_serving_lb12", "gru_predictions_lb12_2026-11-17_origin2026-10.csv")):
        newest = _predict(run_dir)
        files.append(str(newest))
        compare(tag, pd.read_csv(newest), pd.read_csv(EXP / exp), ["market", "h"])
    run(["src/gru_lookback_ensemble.py", "live", "--files", *files, "--out", str(OUT / "gru_predictions.csv")])
    compare("4d GRU lookback ensemble, live", pd.read_csv(OUT / "gru_predictions.csv"),
            pd.read_csv(EXP / "gru_predictions_lbens_2026-11-17_origin2026-10.csv"), ["market", "h"])
    run(["src/gru_lookback_ensemble.py", "backtest", "--runs", "outputs/d75_monthly_parity_pit", "outputs/d75_monthly_parity_pit_lb9",
         "outputs/d75_monthly_parity_pit_lb12", "--out", str(OUT / "lbens_backtest")])
    for h in (1, 3, 6):
        for f, k in (("predictions_paired.csv", ["origin", "market"]), ("forecasts.csv", ["seed", "origin", "market"])):
            compare(f"4e ensemble backtest h{h} {f}", pd.read_csv(OUT / f"lbens_backtest/h{h}/{f}"),
                    pd.read_csv(ROOT / f"outputs/d75_monthly_parity_pit_lbens/h{h}/{f}"), k)


def s5():
    run(["src/analyst_forecast.py", "--inputs", "data/analyst_inputs", "--out", "outputs/joint_forecast/analyst_forecasts.csv"])
    compare("5 Inflation Adjusted forecasts", pd.read_csv(ROOT / "outputs/joint_forecast/analyst_forecasts.csv"),
            pd.read_csv(EXP / "analyst_forecasts.csv"), ["h", "origin", "market"])


def s6():
    run(["src/joint_forecast.py", "live", "--analyst", "outputs/joint_forecast/analyst_forecasts.csv", "--gru",
         str(OUT / "gru_predictions.csv"),
         "--out", "outputs/joint_forecast/predictions/verify.csv", "--client-out", "outputs/joint_forecast/predictions/verify_client.csv"])
    compare("6a joint live forecast and ranges (internal file)", pd.read_csv(ROOT / "outputs/joint_forecast/predictions/verify.csv"),
            pd.read_csv(EXP / "joint_predictions_2026-11-30_internal.csv"), ["market", "h"])
    compare("6b delivered client file", pd.read_csv(ROOT / "outputs/joint_forecast/predictions/verify_client.csv"),
            pd.read_csv(EXP / "joint_predictions_2026-11-30_client.csv"), ["market", "horizon_months"])


def s7():
    run(["src/joint_forecast.py", "evaluate", "--analyst", "outputs/joint_forecast/analyst_forecasts.csv", "--out", "outputs/joint_forecast/backtest"])
    compare("7a backtest summary", pd.read_csv(ROOT / "outputs/joint_forecast/backtest/summary.csv"), pd.read_csv(EXP / "backtest_summary.csv"))
    compare("7b two-period test", pd.read_csv(ROOT / "outputs/joint_forecast/backtest/keep_rule.csv"), pd.read_csv(EXP / "backtest_keep_rule.csv"))
    run(["src/joint_production_checks.py", "--analyst", "outputs/joint_forecast/analyst_forecasts.csv", "--out", "outputs/joint_forecast/production_checks"])
    for f in ("1_d45_and_accuracy", "2_direction_bias", "3_ranges"):
        compare(f"7 {f}", pd.read_csv(ROOT / f"outputs/joint_forecast/production_checks/{f}.csv"), pd.read_csv(EXP / f"{f}.csv"))


def s8():
    run(["src/analyst_truncation_test.py", "--inputs", "data/analyst_inputs",
         "--origins", "2018-03", "2020-07", "2022-11", "2024-06", "2024-12", "2025-05", "2025-09", "2026-02", "--out", str(OUT)])
    t = pd.read_csv(OUT / "4_analyst_truncation_test.csv")
    ok = (t.max_rel_diff.fillna(0) < 1e-9).all() and (t.n_missing_in_truncated == 0).all()
    results.append(("8 truncation test of the analyst's code", "PASS" if ok else "FAIL", f"max relative difference {t.max_rel_diff.max():.1e}"))


MONTHS = ["2026-07", "2026-08", "2026-09", "2026-10"]
UPDATE_SOURCES = ["--consolidated", "sources/analyst_inputs/20261111_AnalystWhitePrices_FromPanelV15_2026-07_2026-10_v1.xlsx",
                  "--weekly-white", "sources/analyst_inputs/20261111_FEWSNET_API_Nigeria_WeeklyMaizeWhite_v1.csv",
                  "--weekly-yellow", "sources/analyst_inputs/20261111_FEWSNET_API_Nigeria_WeeklyMaizeYellow_v1.csv",
                  "--fewsnet-monthly", "sources/analyst_inputs/20261111_FEWSNET_API_Nigeria_AllRows_Monthly_2026-07_2026-10_v1.csv",
                  "--cbn", "data/external/20261106_CBN_API_Nigeria_USDNGN_Daily_2001-12_2026-11_v1.csv",
                  "--parity", "data/external/20261106_NADIH_ImportParity_Maize_Monthly_2006-01_2026-10_AugSepFobFRED_OctStandin_v1.csv"]


def s9():
    run(["src/analyst_inputs_update.py", "--check", "--months", *MONTHS, "--inputs", "data/analyst_inputs", *UPDATE_SOURCES,
         "--report", str(OUT / "analyst_inputs_update_check.csv")])
    compare("9a monthly input update vs shipped inputs", pd.read_csv(OUT / "analyst_inputs_update_check.csv"),
            pd.read_csv(EXP / "analyst_inputs_update_check_2026-07_2026-10.csv"))
    copy = OUT / "analyst_inputs_rebuilt"
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(ROOT / "data/analyst_inputs", copy)
    run(["src/analyst_inputs_update.py", "--months", *MONTHS, "--inputs", str(copy), *UPDATE_SOURCES])
    run(["src/analyst_forecast.py", "--inputs", str(copy), "--out", str(OUT / "analyst_forecasts_rebuilt.csv")])
    k = ["h", "origin", "market"]
    a = pd.read_csv(OUT / "analyst_forecasts_rebuilt.csv").set_index(k).sort_index()
    e = pd.read_csv(EXP / "analyst_forecasts.csv").set_index(k).sort_index()
    assert a.index.equals(e.index), "forecast rows differ"
    assert (a.recommended.isna() == e.recommended.isna()).all(), "forecasts missing in different places"
    rel = (a.recommended / e.recommended - 1).abs()
    worst = float(rel.max())
    results.append(("9b inputs rewritten from sources, forecasts rerun", "PASS" if worst <= RTOL else "FAIL",
                    f"max relative difference {worst:.1e}"))


def s10():
    c = OUT / "climate"
    shutil.rmtree(c, ignore_errors=True)
    shutil.copytree(ROOT / "tools/climate", c)
    h = "data/external/hdx_20261106/20261106_HDX_WFP_Nigeria_Adm1_"
    for kind, f, start in (("rainfall", "Rainfall_rfh", "2026-01-01"), ("ndvi", "NDVI_vim", "2026-05-21")):
        sheet = str(c / f"data/raw/{kind}_dekadal_2006_2026.xlsx")
        run(["src/climate_refresh.py", "sheets", "--kind", kind, "--hdx", h + f + "_Dekadal_2026_v1.csv", "--sheet", sheet,
             "--replace-from", start, "--out", sheet])
    r = subprocess.run([PY, "src/climate_assignment.py", "--end", "2026-09-30"], cwd=c, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    run(["src/climate_refresh.py", "drivers", "--weekly", "data/panel_weekly_oos2026_fewsdiesel_rev20261106.parquet",
         "--climate", str(c / "data/processed/climate_weekly_by_market.parquet"), "--climate-from", "2026-01-01",
         "--fewsnet-monthly", "sources/analyst_inputs/20261106_FEWSNET_API_Nigeria_AllRows_Monthly_2026-07_2026-09_v1.csv",
         "--diesel-month", "2026-09", "--out", str(OUT / "weekly_drivers.parquet")])
    compare("10 weekly drivers rebuilt", pd.read_parquet(OUT / "weekly_drivers.parquet"),
            pd.read_parquet(ROOT / "data/panel_weekly_oos2026_fewsdiesel_v20261106.parquet"))


if __name__ == "__main__":
    for name, fn in [("1 unit tests", s1), ("2 gap-filled panel from sources", s2), ("3 monthly panel and grid", s3),
                     ("4 GRU live forecast", s4), ("5 Inflation Adjusted forecasts", s5), ("6 joint live forecast", s6),
                     ("7 backtest and production checks", s7), ("8 truncation test", s8),
                     ("9 monthly input update from sources", s9), ("10 weekly drivers from sources", s10)]:
        step(name, fn)
    fails = [r for r in results if r[1] != "PASS"]
    print("\n" + "\n".join(f"{s:4s}  {n}: {d}" for n, s, d in results))
    print(f"\n{len(results) - len(fails)} of {len(results)} checks passed")
    sys.exit(1 if fails else 0)
