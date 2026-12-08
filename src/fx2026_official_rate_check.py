"""E-015 (2026-12-08): does the analyst model read better with the official CBN rate in place of the street rate for 2026?

In 2026 the street (parallel) and official naira rates have moved almost together. This check copies the analyst
inputs, sets fx_parallel = fx_official for every 2026 month, reruns his model (his code in vendor/analyst_v4/ is not
touched; only the input table differs) and scores the joint forecast against the unchanged copy.

    python src/fx2026_official_rate_check.py --inputs data/analyst_inputs --out <folder>

Then score the two joint backtests with `python src/joint_forecast.py evaluate --analyst <folder>/<base|var>/analyst.csv
--out <folder>/<base|var>/backtest` (run where the GRU backtests live, e.g. the v8.1 recreation pack).
Result on 8 Dec 2026 (2026 forecasts, 0.5% standard): forecasts moved by about 0.3%; 1 month direction 73.6 vs 72.2%,
error 4.57 vs 4.55%; 3 months 8.21 vs 7.94%; 6 months 8.88 vs 8.66%. Not adopted: the street rate stays.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", default="data/analyst_inputs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--year", default="2026", help="months whose street rate is replaced by the official rate")
    a = ap.parse_args()
    out = Path(a.out)
    for v in ("base", "var"):
        dst = out / f"inputs_{v}"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(a.inputs, dst, ignore=shutil.ignore_patterns("_backup"))
    p = out / "inputs_var" / "macro_monthly.csv"
    m = pd.read_csv(p)
    sel = m["month"].astype(str).str.startswith(a.year)
    m.loc[sel, "fx_parallel"] = m.loc[sel, "fx_official"]
    m.to_csv(p, index=False)
    print(f"{int(sel.sum())} months of {a.year}: fx_parallel set to fx_official")
    here = Path(__file__).parent
    for v in ("base", "var"):
        (out / v).mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(here / "analyst_forecast.py"), "--inputs", str(out / f"inputs_{v}"),
                        "--out", str(out / v / "analyst.csv")], check=True)


if __name__ == "__main__":
    main()
