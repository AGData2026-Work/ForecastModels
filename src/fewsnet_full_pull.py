"""
Full FEWS NET maize price pull for Nigeria: white and yellow, wholesale and retail, monthly and weekly, every market FEWS NET
reports (owner request, 2026-11-11). Public API, no key or login.

    .venv/bin/python src/fewsnet_full_pull.py --first 2003-10 --last 2026-10 --out-dir data/external/fewsnet_full_<YYYYMMDD>

Steps:
1. Monthly: one request per month for the whole country (fields=full, cache-busting parameter), saved as
   <out-dir>/monthly_raw/<YYYY-MM>.json. A month already saved is not requested again, so a broken run resumes where it
   stopped; delete the folder (or use --refresh) to pull everything fresh.
2. Keep maize rows: product Maize Grain (White) / (Yellow), price type Wholesale / Retail, collection_status Published.
3. Weekly: one request per dataseries (the IDs come from the monthly rows; monthly and weekly share them), saved as
   <out-dir>/weekly_raw/<id>.json.
4. Convert to NGN per kg from each row's unit (100_kg -> / 100, kg -> / 1, any "<n>_kg" -> / n); other units are kept
   but left without a NGN/kg value and counted in the log.
5. Write <out-dir>/<YYYYMMDD>_FEWSNET_API_Nigeria_Maize_FullPanel_<first>_<last>_v1.xlsx: README, one wide sheet per
   series (markets as columns), the long tables, a release log per month (collection_status_changed = when the month went
   public; created / status_changed are FEWS NET's entry dates) and the request log. Long tables also as CSV.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

MONTHLY = "https://fdw.fews.net/api/marketpricefacts.json?country_code=NG&start_date={s}&end_date={e}&fields=full&nocache={n}"
WEEKLY = "https://fdw.fews.net/api/marketpricefacts/?format=json&schedule=Weekly&dataseries={i}&fields=full&nocache={n}"
UA = {"User-Agent": "fewsnet-full-pull/1.0"}
PRODUCTS = {"Maize Grain (White)": "white", "Maize Grain (Yellow)": "yellow"}
TYPES = {"Wholesale": "wholesale", "Retail": "retail"}
KEEP = ["market", "admin_1", "admin_2", "product", "price_type", "collection_schedule", "period_date", "start_date", "value",
        "unit", "currency", "dataseries", "status", "collection_status", "created", "status_changed",
        "collection_status_changed"]


def get(url: str, tries: int = 4) -> list:
    """All rows of one request, following pagination if the API pages the answer."""
    rows = []
    while url:
        for k in range(tries):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180) as r:
                    d = json.load(r)
                break
            except Exception:
                if k == tries - 1:
                    raise
                time.sleep(5 * (k + 1))
        if isinstance(d, list):
            rows.extend(d)
            url = None
        else:
            rows.extend(d.get("results", []))
            url = d.get("next")
    return rows


def cached(path: Path, url: str, refresh: bool) -> tuple[list, bool]:
    if path.exists() and not refresh:
        return json.load(open(path)), False
    rows = get(url)
    path.write_text(json.dumps(rows))
    time.sleep(0.5)
    return rows, True


def per_kg(value, unit) -> float | None:
    if value is None or unit is None:
        return None
    if unit == "kg":
        return float(value)
    m = re.fullmatch(r"(\d+)_kg", str(unit))
    return float(value) / int(m.group(1)) if m else None


def tidy(rows: list) -> pd.DataFrame:
    d = pd.DataFrame([{k: x.get(k) for k in KEEP} for x in rows])
    if d.empty:
        return d
    d = d[d["product"].isin(PRODUCTS) & d["price_type"].isin(TYPES) & d["value"].notna()
          & (d["collection_status"] == "Published")].copy()
    d["ngn_per_kg"] = [per_kg(v, u) for v, u in zip(d["value"], d["unit"])]
    d["series"] = d["product"].map(PRODUCTS) + "_" + d["price_type"].map(TYPES)
    d["period_date"] = pd.to_datetime(d["period_date"]).dt.date
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", default="2003-10", help="first month, YYYY-MM")
    ap.add_argument("--last", required=True, help="last month, YYYY-MM")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--refresh", action="store_true", help="re-request months and series already saved")
    ap.add_argument("--skip-weekly", action="store_true")
    ap.add_argument("--max-series", type=int, default=None, help="testing only: pull at most this many weekly series")
    a = ap.parse_args()
    out = Path(a.out_dir)
    (out / "monthly_raw").mkdir(parents=True, exist_ok=True)
    (out / "weekly_raw").mkdir(parents=True, exist_ok=True)
    log = []

    months = pd.period_range(a.first, a.last, freq="M")
    M = []
    for i, m in enumerate(months):
        url = MONTHLY.format(s=m.start_time.date(), e=m.end_time.date(), n=time.time_ns())
        rows, fresh = cached(out / "monthly_raw" / f"{m}.json", url, a.refresh)
        t = tidy(rows)
        log.append({"request": f"monthly {m}", "rows_all_products": len(rows), "maize_rows": len(t), "fresh": fresh})
        M.append(t)
        print(f"monthly {m}: {len(rows)} rows, {len(t)} maize ({i + 1}/{len(months)})", flush=True)
    M = pd.concat(M, ignore_index=True)
    M = M[M.collection_schedule == "Monthly"]

    W = pd.DataFrame()
    if not a.skip_weekly:
        ids = M.drop_duplicates("dataseries")[["dataseries", "market", "product", "price_type"]]
        if a.max_series:
            ids = ids.head(a.max_series)
        parts = []
        for i, r in enumerate(ids.itertuples()):
            rows, fresh = cached(out / "weekly_raw" / f"{r.dataseries}.json",
                                 WEEKLY.format(i=r.dataseries, n=time.time_ns()), a.refresh)
            t = tidy(rows)
            t = t[(t.market == r.market) & (t["product"] == r.product) & (t.price_type == r.price_type)
                  & (t.collection_schedule == "Weekly")]
            log.append({"request": f"weekly {r.dataseries} {r.market} {r.product} {r.price_type}",
                        "rows_all_products": len(rows), "maize_rows": len(t), "fresh": fresh})
            parts.append(t)
            print(f"weekly {r.dataseries} {r.market} {PRODUCTS[r.product]} {r.price_type}: {len(t)} weeks "
                  f"({i + 1}/{len(ids)})", flush=True)
        W = pd.concat(parts, ignore_index=True) if parts else W

    rel = M.groupby(pd.to_datetime(M.period_date).dt.to_period("M").astype(str)).agg(
        markets=("market", "nunique"), rows=("market", "size"),
        published=("collection_status_changed", "max"), entered_status_changed=("status_changed", "max")).reset_index()
    rel = rel.rename(columns={"period_date": "month"})
    units_unconverted = int(M.ngn_per_kg.isna().sum() + (W.ngn_per_kg.isna().sum() if len(W) else 0))

    stamp = f"{date.today():%Y%m%d}"
    xl = out / f"{stamp}_FEWSNET_API_Nigeria_Maize_FullPanel_{a.first}_{a.last}_v1.xlsx"
    readme = pd.DataFrame([
        ["Source", "FEWS NET Data Warehouse API, marketpricefacts, country NG, fields=full. Public data, no key."],
        ["Pulled", f"{date.today():%d %b %Y} by src/fewsnet_full_pull.py; months {a.first} to {a.last}"],
        ["Series", "white / yellow maize x wholesale / retail; monthly sheets m_<series>, weekly sheets w_<series>; "
                   "markets as columns, NGN per kg (wholesale published per 100 kg, divided by 100; retail per kg)"],
        ["Blanks", "Months or weeks with no published value. Nothing filled."],
        ["Release dates", "release_log.published = collection_status_changed: when the month went public (moves again if "
                          "FEWS NET edits the month later, so for old months it is an upper bound). created and "
                          "status_changed are FEWS NET's entry dates, not release dates."],
        ["Counts", f"monthly maize rows {len(M)}, weekly maize rows {len(W)}, values without a NGN/kg conversion "
                   f"{units_unconverted}, markets {M.market.nunique()}"],
    ], columns=["item", "detail"])
    with pd.ExcelWriter(xl) as w:
        readme.to_excel(w, sheet_name="README", index=False)
        for s in ["white_wholesale", "white_retail", "yellow_wholesale", "yellow_retail"]:
            for tag, D in [("m", M), ("w", W)]:
                if len(D) and (D.series == s).any():
                    D[D.series == s].pivot_table(index="period_date", columns="market", values="ngn_per_kg",
                                                 aggfunc="first").to_excel(w, sheet_name=f"{tag}_{s}")
        rel.to_excel(w, sheet_name="release_log", index=False)
        pd.DataFrame(log).to_excel(w, sheet_name="request_log", index=False)
    M.to_csv(out / f"{stamp}_FEWSNET_API_Nigeria_Maize_Monthly_Long_v1.csv", index=False)
    if len(W):
        W.to_csv(out / f"{stamp}_FEWSNET_API_Nigeria_Maize_Weekly_Long_v1.csv", index=False)
    print(f"\nwrote {xl}\nmonthly rows {len(M)}, weekly rows {len(W)}, markets {M.market.nunique()}, "
          f"unconverted units {units_unconverted}")
    print(rel.tail(6).to_string(index=False))


if __name__ == "__main__":
    main()
