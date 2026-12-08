"""
What a FEWS NET Data Warehouse login shows that a public request does not (owner request, 2026-11-11).

    .venv/bin/python src/fewsnet_auth_compare.py --first 2026-09 --last 2026-11

Asks for the FDW username and password in the terminal (password hidden), gets a token from /api-token-auth/ (falls back
to HTTP basic login if the token request fails), and keeps it in memory only: nothing about the login is written to disk.

The same requests are then made twice, without and with the login:
  monthly  Nigeria, each month first..last, fields=full, no status filter and each collection_status
           (Published, Draft, Submitted, Under Review, Updating)
  weekly   white maize wholesale per dataseries for the scored markets, same months
Maize only is kept for the row files (white / yellow, wholesale / retail).

Writes outputs/fewsnet_auth_compare_<YYYYMMDD>/:
  counts.csv        rows per request, month and access (public / login), all products and maize
  maize_rows.csv    every maize row seen with the login, with seen_public True / False and its timestamps
                    (created, status_changed, collection_status, collection_status_changed)
  login_only.csv    the maize rows only the login shows: what we would get early
"""
from __future__ import annotations

import argparse
import base64
import getpass
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

API = "https://fdw.fews.net"
UA = "fewsnet-auth-compare/1.0"
STATUSES = [None, "Published", "Draft", "Submitted", "Under Review", "Updating"]
PRODUCTS = {"Maize Grain (White)", "Maize Grain (Yellow)"}
SCORED = ["Biu", "Damaturu", "Dandume", "Ibadan, Bodija", "Kano, Dawanau", "Kaura Namoda", "Maiduguri", "Mubi",
          "Potiskum", "Giwa", "Saminaka"]
KEEP = ["market", "product", "price_type", "collection_schedule", "period_date", "value", "unit", "dataseries", "status",
        "collection_status", "created", "status_changed", "collection_status_changed", "modified"]


def login() -> dict:
    user = os.environ.get("FDW_USER") or input("FDW username: ").strip()
    pw = getpass.getpass("FDW password (hidden): ")
    for body, ctype in [(json.dumps({"username": user, "password": pw}).encode(), "application/json"),
                        (urllib.parse.urlencode({"username": user, "password": pw}).encode(),
                         "application/x-www-form-urlencoded")]:
        try:
            req = urllib.request.Request(f"{API}/api-token-auth/", data=body, method="POST",
                                         headers={"Content-Type": ctype, "User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                tok = json.load(r).get("token")
            if tok:
                print("login: token received (kept in memory only)")
                return {"Authorization": f"JWT {tok}"}
        except urllib.error.HTTPError as e:
            print(f"token request ({ctype}) refused: HTTP {e.code}")
    print("login: using HTTP basic instead of a token")
    return {"Authorization": "Basic " + base64.b64encode(f"{user}:{pw}".encode()).decode()}


def get(url: str, auth: dict | None) -> list:
    rows, h = [], {"User-Agent": UA, **(auth or {})}
    while url:
        for k in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=180) as r:
                    d = json.load(r)
                break
            except urllib.error.HTTPError as e:
                if e.code in (401, 403):
                    raise SystemExit(f"HTTP {e.code} on {url.split('?')[0]}: login not accepted for this request")
                if k == 3:
                    raise
                time.sleep(5 * (k + 1))
        if isinstance(d, list):
            rows.extend(d); url = None
        else:
            rows.extend(d.get("results", [])); url = d.get("next")
    time.sleep(0.3)
    return rows


def q(path: str, **p) -> str:
    p["nocache"] = time.time_ns()
    return f"{API}{path}?" + urllib.parse.urlencode({k: v for k, v in p.items() if v is not None}, doseq=True)


def maize(rows: list) -> pd.DataFrame:
    d = pd.DataFrame([{k: x.get(k) for k in KEEP} for x in rows], columns=KEEP)
    return d[d["product"].isin(PRODUCTS)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", default="2026-09")
    ap.add_argument("--last", default=f"{date.today():%Y-%m}")
    ap.add_argument("--out", default=f"outputs/fewsnet_auth_compare_{date.today():%Y%m%d}")
    ap.add_argument("--country", nargs="+", default=["NG"],
                    help="country codes; e.g. KE ET SO MW ZW YE HT had Sep public but not Oct on 11 Nov 2026, so their "
                         "Oct is likely entered but unpublished: a login with access would show it")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    auth = login()
    counts, seen = [], {"public": [], "login": []}
    months = pd.period_range(a.first, a.last, freq="M")

    for m in months:
        for st in STATUSES:
            for acc, h in [("public", None), ("login", auth)]:
                rows = get(q("/api/marketpricefacts.json", country_code=a.country, start_date=m.start_time.date(),
                             end_date=m.end_time.date(), fields="full", collection_status=st), h)
                mz = maize(rows)
                counts.append({"request": "monthly", "month": str(m), "collection_status": st or "(no filter)",
                               "access": acc, "rows_all": len(rows), "maize_rows": len(mz)})
                if st is None:
                    mz = mz.assign(access=acc); seen[acc].append(mz)
            print(f"monthly {m} {st or '(no filter)'}: public {counts[-2]['maize_rows']}, login {counts[-1]['maize_rows']} maize rows")

    # weekly per dataseries: IDs from anything the login can see for the scored markets
    L = pd.concat(seen["login"], ignore_index=True) if seen["login"] else pd.DataFrame(columns=KEEP)
    ids = L[(L["product"] == "Maize Grain (White)") & (L.price_type == "Wholesale") & L.market.isin(SCORED)
            ].drop_duplicates("dataseries")[["dataseries", "market"]]
    for r in ids.itertuples():
        for acc, h in [("public", None), ("login", auth)]:
            rows = get(q("/api/marketpricefacts/", format="json", schedule="Weekly", dataseries=r.dataseries,
                         fields="full", start_date=months[0].start_time.date(), end_date=months[-1].end_time.date()), h)
            mz = maize(rows)
            mz = mz[mz.collection_schedule == "Weekly"].assign(access=acc)
            seen[acc].append(mz)
            counts.append({"request": f"weekly {r.market}", "month": f"{months[0]}..{months[-1]}",
                           "collection_status": "(no filter)", "access": acc, "rows_all": len(rows),
                           "maize_rows": len(mz)})
        print(f"weekly {r.market}: public {counts[-2]['maize_rows']}, login {counts[-1]['maize_rows']} weeks")

    C = pd.DataFrame(counts)
    C.to_csv(out / "counts.csv", index=False)
    key = ["market", "product", "price_type", "collection_schedule", "period_date"]
    P = pd.concat(seen["public"], ignore_index=True)
    L = pd.concat(seen["login"], ignore_index=True)
    pub = set(map(tuple, P[key].astype(str).values))
    L["seen_public"] = [tuple(x) in pub for x in L[key].astype(str).values]
    L = L.drop(columns="access").sort_values(["period_date", "collection_schedule", "market", "product", "price_type"])
    L.to_csv(out / "maize_rows.csv", index=False)
    lo = L[~L.seen_public]
    lo.to_csv(out / "login_only.csv", index=False)

    pd.set_option("display.width", 220)
    print("\nRows by month and status, public vs login (maize):")
    print(C[C.request == "monthly"].pivot_table(index=["month", "collection_status"], columns="access",
                                                values="maize_rows", aggfunc="sum").to_string())
    print(f"\nmaize rows visible only with the login: {len(lo)}")
    if len(lo):
        lo = lo.assign(month=pd.to_datetime(lo.period_date).dt.to_period("M").astype(str))
        print(lo.groupby(["month", "collection_schedule", "collection_status"]).agg(
            rows=("market", "size"), markets=("market", "nunique"), approved_latest=("status_changed", "max"),
            collection_status_changed=("collection_status_changed", "max")).to_string())
    print(f"\nwrote {out}/counts.csv, maize_rows.csv, login_only.csv (no login details saved)")


if __name__ == "__main__":
    main()
