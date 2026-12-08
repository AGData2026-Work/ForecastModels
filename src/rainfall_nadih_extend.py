"""
Extend NADIH's CHIRPS rainfall files (by LGA and by state, dekadal) to the latest HDX release, and write the state and
LGA code mapping (owner request, 2026-11-09).

    # monthly, end to end (downloads two public files from HDX; no API key or login is needed):
    python src/rainfall_nadih_extend.py --download data/external/hdx_<YYYYMMDD> \
        --lga-in <rainfall_by_lga_dekadal_chirps csv> --state-in <rainfall_by_state_dekadal_chirps xlsx> --out-dir <dir>

    # add --add-missing to also add every LGA HDX publishes that the input lacks (from Jan 2001) and fill dekads missing
    # inside the input's LGAs; it uses the full-history resource nga-rainfall-subnat-full.csv instead of the 5-year one.

    # from files already on disk:
    python src/rainfall_nadih_extend.py --hdx-csv <nga-rainfall-subnat-5ytd.csv> --admin-xlsx <nga_admin_boundaries.xlsx> \
        --lga-in ... --state-in ... --out-dir <dir>

Sources (both public, CC BY / CC BY-IGO, fetched with HDX's CKAN API, action package_show, no key):
  rainfall  dataset nga-rainfall-subnational, resource nga-rainfall-subnat-5ytd.csv (WFP; CHIRPS v2; last 5 years;
            adm_level 1 = state, 2 = LGA; columns rfh = dekad rainfall mm, rfh_avg = long-term average; version
            final / prelim; row 2 is an HXL tag row). The full-history resource nga-rainfall-subnat-full.csv (158 MB) is
            only needed for history older than 5 years.
  codes     dataset cod-ab-nga (OCHA COD-AB), resource nga_admin_boundaries.xlsx, sheets nga_admin1 / nga_admin2.

Rules:
- Rows before the replace-from dekad are kept exactly as delivered. Replace-from = the earliest dekad in the input that
  is preliminary or differs from current HDX (checked over the last 12 months of the input); every earlier dekad from
  2022 on is compared with HDX and the mismatches counted in the log (expected 0).
- State codes: ISO 3166-2:NG code per OCHA pcode, read from the input LGA file (lga_pcode prefix -> state_code) and
  checked against the input state file's values; names from COD-AB.
- LGAs that HDX splits into two areas (same PCODE, two adm_id): the input history was built per LGA by one rule, either
  the pixel-weighted mean of the two areas or one of the two areas. The rule is learned per LGA from the overlap (the
  one that reproduces every final input value from 2022 on to 0.01) and applied to the new dekads; logged.
- New rows: value as HDX gives it (string copied, not re-rounded), weighted means to 6 decimals; source_ref ends final /
  prelim; LGA file: is_estimate true and the CHIRPS preliminary note on prelim rainfall_mm rows (as the input does).
Writes <out-dir>/<YYYYMMDD>_NADIH-HDX_Rainfall_LGA_Dekadal_..._v1.csv, ..._State_..._v1.xlsx,
<YYYYMMDD>_OCHA-HDX_Mapping_Nigeria_StatesLGAs_Pcodes_v1.xlsx and a .log.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

CKAN = "https://data.humdata.org/api/3/action/package_show?id={}"
UA = {"User-Agent": "rainfall-refresh/1.0"}
RAIN_DS, RAIN_RES = "nga-rainfall-subnational", "nga-rainfall-subnat-5ytd.csv"
RAIN_FULL = "nga-rainfall-subnat-full.csv"     # 158 MB, from 1981; needed by --add-missing
START = "2001-01-01"                            # first dekad of the NADIH files
COD_DS, COD_RES = "cod-ab-nga", "nga_admin_boundaries.xlsx"
REF = "HDX, WFP Nigeria rainfall indicators at subnational level (CHIRPS v2), {}"
PRELIM_NOTE = "CHIRPS preliminary product; replaced by the final product when published"
MEAS = [("rfh", "rainfall_mm"), ("rfh_avg", "rainfall_lta_mm")]
TOL = 0.01
WMEAN = ", pixel-weighted mean of 2 WFP units for this P-code"   # NADIH's wording on these rows


def fetch(dataset: str, resource: str, out_dir: Path) -> tuple[Path, str]:
    """Download one resource of an HDX dataset through the public CKAN API (no key). Returns (path, last_modified)."""
    with urllib.request.urlopen(urllib.request.Request(CKAN.format(dataset), headers=UA), timeout=60) as r:
        res = next(x for x in json.load(r)["result"]["resources"] if x["name"] == resource)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / resource
    with urllib.request.urlopen(urllib.request.Request(res["url"], headers=UA), timeout=600) as r, open(dest, "wb") as f:
        f.write(r.read())
    return dest, res.get("last_modified", "")


def load_hdx(path: Path) -> pd.DataFrame:
    h = pd.read_csv(path, skiprows=[1], dtype={"rfh": str, "rfh_avg": str, "PCODE": str},
                    usecols=["date", "adm_level", "adm_id", "PCODE", "n_pixels", "rfh", "rfh_avg", "version"])
    h["row"] = h.index + 3                       # file row: 1 header, 2 HXL tags
    h["date"] = pd.to_datetime(h["date"])
    h = h[h.date >= START].copy()
    for c, _ in MEAS:
        h[c + "_f"] = h[c].astype(float)
    return h


def lga_series(h2: pd.DataFrame, hist: pd.DataFrame, log: dict) -> pd.DataFrame:
    """One value per (PCODE, date, measure). Split LGAs: the rule that reproduces the input history."""
    cnt = h2.groupby("PCODE").adm_id.nunique()
    split = cnt[cnt > 1].index
    one = h2[~h2.PCODE.isin(split)]
    rows = []
    for c, m in MEAS:
        rows.append(pd.DataFrame({"lga_pcode": one.PCODE, "period_start": one.date, "measure": m, "value": one[c],
                                  "version": one.version, "rows": one.row.astype(str)}))
    rules = {}
    for p in split:
        g = h2[h2.PCODE == p]
        hv = hist[hist.lga_pcode == p]
        cands = {f"area adm_id {a}": (lambda d, a=a: d[d.adm_id == a]) for a in sorted(g.adm_id.unique())}
        best = None
        for name in ["pixel-weighted mean"] + list(cands):
            vals = []
            for c, m in MEAS:
                if name == "pixel-weighted mean":
                    v = g.groupby("date").apply(lambda d: np.average(d[c + "_f"], weights=d.n_pixels), include_groups=False)
                else:
                    v = cands[name](g).set_index("date")[c + "_f"]
                x = hv[hv.measure == m].set_index("period_start").value.astype(float)
                both = x.index.intersection(v.index)
                vals.append(np.abs(x[both] - v[both]).max() if len(both) else np.inf)
            if max(vals) < TOL:
                best = name
                break
        if best is None:
            raise SystemExit(f"{p}: no rule reproduces the input history; check before extending")
        rules[p] = best
        for c, m in MEAS:
            if best == "pixel-weighted mean":
                a = g.groupby("date").apply(lambda d: pd.Series({"value": f"{np.average(d[c + '_f'], weights=d.n_pixels):.6f}",
                                                                   "version": d.version.iloc[0],
                                                                   "rows": " and ".join(map(str, d.row))}), include_groups=False)
                rows.append(a.reset_index().rename(columns={"date": "period_start"}).assign(lga_pcode=p, measure=m))
            else:
                d = cands[best](g)
                rows.append(pd.DataFrame({"lga_pcode": p, "period_start": d.date, "measure": m, "value": d[c],
                                          "version": d.version, "rows": d.row.astype(str)}))
    log["lga_split_areas_rule"] = rules
    return pd.concat(rows, ignore_index=True)


def replace_from(old: pd.DataFrame, new: pd.DataFrame, key: str, log: dict, tag: str) -> pd.Timestamp:
    is_prelim = old.source_ref.str.contains(r"\), prelim", regex=True)
    x = old.merge(new[[key, "period_start", "measure", "value"]].rename(columns={"value": "hdx"}),
                  on=[key, "period_start", "measure"], how="inner")
    x["diff"] = (x.value.astype(float) - x.hdx.astype(float)).abs() >= TOL
    last = old.period_start.max()
    recent = x[x["diff"] & (x.period_start > last - pd.DateOffset(months=12))].period_start
    cands = [d for d in [old.loc[is_prelim, "period_start"].min(), recent.min()] if pd.notna(d)]
    rf = min(cands) if cands else last + pd.Timedelta(days=10)
    before = x[x.period_start < rf]
    log[tag] = {"replace_from": str(rf.date()), "input_last_dekad": str(last.date()),
                "input_prelim_dekads": sorted({str(d.date()) for d in old.loc[is_prelim, "period_start"]}),
                "compared_with_hdx_before_replace_from": int(len(before)),
                "mismatches_before_replace_from": int(before["diff"].sum()),
                "first_compared_dekad": str(before.period_start.min().date()) if len(before) else None}
    if before["diff"].any():
        log[tag]["mismatch_examples"] = before[before["diff"]].head(10).astype(str).to_dict("records")
    return rf


def new_rows(series: pd.DataFrame, rf: pd.Timestamp | None, src: str) -> pd.DataFrame:
    n = (series if rf is None else series[series.period_start >= rf]).copy()
    n["source_ref"] = [REF.format(v) + (WMEAN if " and " in r else "") for v, r in zip(n.version, n.rows)]
    n["source_row"] = [f"Extension {date.today():%Y-%m-%d}, {src}, row{'s' if ' and ' in r else ''} {r}"
                       + (", pixel-weighted mean" if " and " in r else "") for r in n.rows]
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", help="folder to download the two HDX files into (no key needed)")
    ap.add_argument("--hdx-csv")
    ap.add_argument("--admin-xlsx")
    ap.add_argument("--lga-in", required=True)
    ap.add_argument("--state-in", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--add-missing", action="store_true",
                    help="also add every LGA HDX publishes that the input file lacks, from Jan 2001, and fill dekads missing "
                         "inside the input's LGAs; needs the full-history file (--download fetches it)")
    a = ap.parse_args()
    log: dict = {"run": str(date.today())}
    if a.download:
        hp, hmod = fetch(RAIN_DS, RAIN_FULL if a.add_missing else RAIN_RES, Path(a.download))
        cp, cmod = fetch(COD_DS, COD_RES, Path(a.download))
    else:
        hp, hmod, cp, cmod = Path(a.hdx_csv), "", Path(a.admin_xlsx), ""
    log["hdx_rainfall"] = {"file": str(hp), "last_modified": hmod}
    log["cod_ab"] = {"file": str(cp), "last_modified": cmod}
    h = load_hdx(hp)
    latest = h.date.max()
    src = f"{hp.name} (HDX{', modified ' + hmod[:10] if hmod else ''})"
    if a.add_missing and h.date.min() > pd.Timestamp(START):
        raise SystemExit(f"--add-missing needs history from {START}; {hp.name} starts {h.date.min():%Y-%m-%d} (use {RAIN_FULL})")
    a1 = pd.read_excel(cp, "nga_admin1")
    a2 = pd.read_excel(cp, "nga_admin2")
    stamp = f"{date.today():%Y%m%d}"
    out = Path(a.out_dir)

    # ---- LGA file ----------------------------------------------------------------------------------------------
    hist = pd.read_csv(a.lga_in, usecols=["state_code", "lga_pcode", "period_start", "measure", "value", "source_ref"],
                       dtype={"value": str}, parse_dates=["period_start"], encoding="utf-8-sig")
    iso = hist.assign(p=hist.lga_pcode.str[:5]).groupby("p").state_code.agg(lambda s: s.unique().tolist())
    if iso.map(len).max() != 1:
        raise SystemExit("an OCHA state prefix maps to more than one state_code in the LGA file")
    iso = iso.str[0]
    h2 = h[h.adm_level == 2]
    fin = hist[(hist.period_start >= "2022-01-01") & hist.source_ref.str.contains(r"\), final", regex=True)]   # rules learned on final values only
    first = START if a.add_missing else "2022-01-01"
    ser = lga_series(h2[h2.date >= first], fin, log)
    rf_l = replace_from(hist[hist.period_start >= first], ser, "lga_pcode", log, "lga")
    in_file = set(hist.lga_pcode.unique())
    ser = ser.merge(hist[["lga_pcode", "period_start", "measure"]].assign(_have=True), how="left",
                    on=["lga_pcode", "period_start", "measure"])
    take = ser.lga_pcode.isin(in_file) & (ser.period_start >= rf_l)
    gap = add_lga = pd.Series(False, index=ser.index)
    if a.add_missing:
        gap = ser.lga_pcode.isin(in_file) & (ser.period_start < rf_l) & ser._have.isna()
        add_lga = ~ser.lga_pcode.isin(in_file)
    nl = new_rows(ser[take | gap | add_lga].drop(columns="_have"), None, src)
    nl["state_code"] = nl.lga_pcode.str[:5].map(iso)
    order = {"rainfall_mm": 0, "rainfall_lta_mm": 1}
    by_lga = {k: g for k, g in nl.groupby("lga_pcode")}
    missing_lgas = sorted(set(by_lga) - in_file)
    cite = ("World Food Programme (WFP) on the Humanitarian Data Exchange (HDX), Nigeria: Rainfall Indicators at Subnational "
            f"Level, file {hp.name}{' modified ' + hmod[:10] if hmod else ''}; upstream Climate Hazards Center, UC Santa "
            f"Barbara (CHIRPS). Added on {date.today():%d %b %Y} to NADIH, Rainfall by LGA, dekadal (CHIRPS), version 1.0 "
            "(dekads, LGAs or gaps that version does not hold).")
    lic = "CC BY (Creative Commons Attribution International), as published on HDX: https://data.humdata.org/dataset/nga-rainfall-subnational"
    lga_out = out / f"{stamp}_NADIH-HDX_Rainfall_LGA_Dekadal_2001-01_{latest:%Y-%m}_v1.csv"
    seen, kept, dropped, added = set(), 0, 0, 0
    with open(a.lga_in, encoding="utf-8-sig", newline="") as fi, open(lga_out, "w", encoding="utf-8-sig", newline="") as fo:
        rd, wr = csv.reader(fi), csv.writer(fo)
        hdr = next(rd)
        wr.writerow(hdr)
        ix = {c: i for i, c in enumerate(hdr)}
        rf_s = str(rf_l.date())
        queue = list(missing_lgas)          # LGAs new to the file, written in P-code order (the file's order)

        def as_line(r) -> list:
            pre = r.version == "prelim" and r.measure == "rainfall_mm"
            row = {"geo_level": "lga", "state_code": r.state_code, "lga_pcode": r.lga_pcode,
                   "period_start": f"{r.period_start:%Y-%m-%d}", "period_type": "dekad", "measure": r.measure,
                   "value": r.value, "unit": "mm", "source_ref": r.source_ref, "is_estimate": "true" if pre else "false",
                   "estimate_method": PRELIM_NOTE if pre else "", "source_row": r.source_row, "source": cite, "licence": lic}
            return [row[c] for c in hdr]

        def write_block(p, lines):
            nonlocal added
            new = [as_line(r) for r in by_lga[p].itertuples()] if p in by_lga else []
            added += len(new)
            for x in sorted(lines + new, key=lambda x: (x[ix["period_start"]], order[x[ix["measure"]]])):
                wr.writerow(x)

        def write_missing_before(p):
            while queue and (p is None or queue[0] < p):
                write_block(queue.pop(0), [])

        cur, block = None, []
        for line in rd:
            p = line[ix["lga_pcode"]]
            if p != cur:
                if cur is not None:
                    write_block(cur, block)
                if p in seen:
                    raise SystemExit(f"{p}: the LGA file is not grouped by LGA")
                if cur is not None and p < cur:
                    raise SystemExit("the LGA file is not in P-code order")
                write_missing_before(p)
                seen.add(p)
                cur, block = p, []
            if line[ix["period_start"]] >= rf_s:
                dropped += 1
                continue
            block.append(line)
            kept += 1
        if cur is not None:
            write_block(cur, block)
        write_missing_before(None)
    names = a2.set_index("adm2_pcode")
    gaps = nl[nl.lga_pcode.isin(in_file) & (nl.period_start < rf_l)]
    log["lga_added"] = {"lgas": len(missing_lgas), "rows": int(nl.lga_pcode.isin(missing_lgas).sum()),
                        "list": {p: f"{names.adm2_name.get(p)}, {names.adm1_name.get(p)}" for p in missing_lgas}}
    log["lga_gaps_filled"] = {f"{p} {names.adm2_name.get(p)}": {"rows": len(g), "from": str(g.period_start.min().date()),
                                                                "to": str(g.period_start.max().date())}
                              for p, g in gaps.groupby("lga_pcode")}
    log["lga"].update({"file_in": a.lga_in, "file_out": str(lga_out), "lgas_in": len(seen),
                       "lgas_out": len(seen) + len(missing_lgas), "rows_kept": kept,
                       "rows_replaced": dropped, "rows_added": added, "latest_dekad": str(latest.date()),
                       "prelim_dekads_out": sorted({str(d.date()) for d in nl[nl.version == "prelim"].period_start}),
                       "hdx_lgas_not_in_output": int(len(set(h2.PCODE) - seen - set(missing_lgas))),
                       "cod_lgas_not_in_output": int(len(set(a2.adm2_pcode) - seen - set(missing_lgas)))})

    # ---- state file ----------------------------------------------------------------------------------------------
    st = pd.read_excel(a.state_in, "Data", dtype={"value": float})
    st["period_start"] = pd.to_datetime(st.period_start)
    h1 = h[h.adm_level == 1]
    pc2iso = iso.to_dict()
    s1 = pd.concat([pd.DataFrame({"state_code": h1.PCODE.map(pc2iso), "period_start": h1.date, "measure": m,
                                  "value": h1[c], "version": h1.version, "rows": h1.row.astype(str)}) for c, m in MEAS])
    if s1.state_code.isna().any():
        raise SystemExit("an HDX state pcode has no state_code")
    rf_s = replace_from(st[st.period_start >= "2022-01-01"], s1, "state_code", log, "state")
    ns = new_rows(s1, rf_s, src)
    keep = st[st.period_start < rf_s]
    add = pd.DataFrame({"geo_level": "state", "state_code": ns.state_code, "lga_pcode": np.nan,
                        "period_start": ns.period_start, "period_type": "dekad", "measure": ns.measure,
                        "value": ns.value.astype(float), "unit": "mm", "source_ref": ns.source_ref, "source_row": ns.source_row})
    S = pd.concat([keep, add], ignore_index=True)
    S = S.assign(_m=S.measure.map(order)).sort_values(["state_code", "period_start", "_m"]).drop(columns="_m")
    S["period_start"] = S.period_start.dt.date
    rain = S[S.measure == "rainfall_mm"]
    n_per = rain.groupby("state_code").size()
    lta = S[S.measure == "rainfall_lta_mm"].groupby("state_code").size()
    pre = S[S.source_ref.str.contains(r"\), prelim", regex=True) & (S.measure == "rainfall_mm")]
    state_out = out / f"{stamp}_NADIH-HDX_Rainfall_State_Dekadal_2001-01_{latest:%Y-%m}_v1.xlsx"
    readme = [
        ["README"], [],
        ["Title", "Rainfall by state, dekadal (CHIRPS), extended to the latest HDX release"],
        ["Description", f"Rainfall in millimetres and its long-term average for all 36 states and the Federal Capital Territory, "
                        f"for every ten-day period from January 2001 to the period starting {latest:%-d %B %Y}. Rows before "
                        f"{rf_s:%-d %B %Y} are NADIH's version 1.2 as delivered; from {rf_s:%-d %B %Y} on they come from the "
                        f"World Food Programme on HDX ({RAIN_RES}{', modified ' + hmod[:10] if hmod else ''})."],
        ["Built by", f"Augmentum Advisory, {date.today():%d %b %Y}, src/rainfall_nadih_extend.py. Not a NADIH release."],
        ["Based on", "NADIH, Lagos Business School (2026). Rainfall by state, dekadal (CHIRPS), version 1.2, 17 Oct 2026. "
                     "https://staging.nadih.org/datasets/rainfall-state-dekadal/v/1.2"],
        ["Original source", "Nigeria: Rainfall Indicators at Subnational Level, https://data.humdata.org/dataset/nga-rainfall-subnational"],
        ["State codes", "Checked against OCHA's official codes (COD-AB, nga_admin_boundaries.xlsx): the state behind every source "
                        "number NG001 to NG037 agrees with v1.2's alphabetical assignment, and every value before the replaced "
                        "dekads matches HDX. See the mapping workbook."],
        ["Replaced", f"Dekads from {rf_s:%-d %B %Y} were replaced because v1.2 held them as preliminary or from an earlier "
                     f"download that differs from HDX's final values."],
        ["Preliminary", f"{pre.period_start.nunique()} dekads ({', '.join(sorted({str(d) for d in pre.period_start}))}) are CHIRPS "
                        "preliminary (source_ref ends 'prelim') and will be replaced when the final product is published."],
        ["Rows in this file", len(S)],
        ["Coverage", f"Every state has rainfall for {n_per.min()} periods and a long-term average for {lta.min()}."],
        ["Range", f"Rainfall from {rain.value.min():g} to {rain.value.max():g} mm per dekad; {int((rain.value == 0).sum())} readings of 0 mm (dry periods, true readings)."],
        ["Columns", "As version 1.2: geo_level, state_code, lga_pcode (blank), period_start, period_type, measure, value, unit, "
                    "source_ref, source_row. source_row on new rows names the HDX file and its row (row 1 header, row 2 HXL tags)."],
        ["Licence", "CC BY (Creative Commons Attribution International)"],
    ]
    with pd.ExcelWriter(state_out) as w:
        pd.DataFrame(readme).to_excel(w, sheet_name="README", index=False, header=False)
        S.to_excel(w, sheet_name="Data", index=False)
    log["state"].update({"file_in": a.state_in, "file_out": str(state_out), "rows_kept": int(len(keep)),
                         "rows_replaced": int((st.period_start >= rf_s).sum()), "rows_added": int(len(add)),
                         "rows_out": int(len(S)), "latest_dekad": str(latest.date())})

    # ---- mapping ----------------------------------------------------------------------------------------------
    states = a1[["adm1_pcode", "adm1_name", "area_sqkm", "center_lat", "center_lon"]].rename(
        columns={"adm1_pcode": "state_pcode", "adm1_name": "state_name"})
    states.insert(2, "iso_3166_2", states.state_pcode.map(pc2iso))
    lat = h2[h2.date == latest].groupby("PCODE").agg(hdx_areas=("adm_id", "nunique"), hdx_pixels=("n_pixels", "sum"))
    lg = a2[["adm2_pcode", "adm2_name", "adm1_pcode", "adm1_name", "sendist_en", "sendistpcode", "area_sqkm",
             "center_lat", "center_lon"]].rename(columns={"adm2_pcode": "lga_pcode", "adm2_name": "lga_name",
                                                          "adm1_pcode": "state_pcode", "adm1_name": "state_name",
                                                          "sendist_en": "senatorial_district", "sendistpcode": "senatorial_district_pcode"})
    lg.insert(4, "iso_3166_2", lg.state_pcode.map(pc2iso))
    lg = lg.join(lat, on="lga_pcode")
    lg["in_hdx_rainfall"] = lg.lga_pcode.isin(h2.PCODE)
    lg["in_nadih_lga_file"] = lg.lga_pcode.isin(seen)
    lg["in_extended_lga_file"] = lg.lga_pcode.isin(seen | set(missing_lgas))
    lg["split_area_rule"] = lg.lga_pcode.map(log["lga_split_areas_rule"])
    mp_out = out / f"{stamp}_OCHA-HDX_Mapping_Nigeria_StatesLGAs_Pcodes_v1.xlsx"
    mreadme = pd.DataFrame([
        ["Title", "Nigeria state and LGA codes: OCHA P-codes, ISO 3166-2:NG state codes, names"],
        ["Source", f"OCHA Common Operational Dataset, administrative boundaries (COD-AB), HDX dataset cod-ab-nga, {COD_RES}"
                   f"{' modified ' + cmod[:10] if cmod else ''}; boundaries valid from 2019-04-17 (v01). Licence CC BY-IGO."],
        ["States", "37 rows. state_pcode = the NG001 to NG037 numbers WFP/HDX uses; iso_3166_2 = the code NADIH uses (NG-AB ...), "
                   "taken from NADIH's LGA file and confirmed by matching every state's rainfall to HDX."],
        ["LGAs", f"{len(lg)} rows. lga_pcode = OCHA admin-2 P-code (as in NADIH's LGA file and WFP's PCODE column). "
                 f"in_hdx_rainfall: WFP publishes rainfall for it ({int(lg.in_hdx_rainfall.sum())}; the rest are areas too small "
                 f"for a CHIRPS pixel). in_nadih_lga_file: present in NADIH's LGA rainfall v1.0 ({int(lg.in_nadih_lga_file.sum())}). "
                 f"in_extended_lga_file: present in this run's extended file ({int(lg.in_extended_lga_file.sum())})."],
        ["Split areas", "hdx_areas = 2: WFP reports the LGA as two separate areas under one P-code. split_area_rule = how NADIH's "
                        "file combines them, learned from its history (pixel-weighted mean, or one of the two areas)."],
    ], columns=["item", "detail"])
    with pd.ExcelWriter(mp_out) as w:
        mreadme.to_excel(w, sheet_name="README", index=False)
        states.to_excel(w, sheet_name="States", index=False)
        lg.to_excel(w, sheet_name="LGAs", index=False)
    log["mapping"] = {"file_out": str(mp_out), "states": len(states), "lgas": len(lg),
                      "lgas_in_hdx": int(lg.in_hdx_rainfall.sum()), "lgas_in_nadih_file": int(lg.in_nadih_lga_file.sum()),
                      "lgas_in_hdx_not_in_nadih_file": int((lg.in_hdx_rainfall & ~lg.in_nadih_lga_file).sum())}
    lp = out / f"{stamp}_NADIH-HDX_Rainfall_Extension_v1.log.json"
    json.dump(log, open(lp, "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in log.items() if k != "lga_split_areas_rule"}, indent=1, default=str))


if __name__ == "__main__":
    main()
