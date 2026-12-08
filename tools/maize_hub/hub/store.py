"""
The shared store: one folder both people can reach (a Google Drive / OneDrive / Dropbox synced folder, a network
share, or later a bucket mounted as a folder).

Rule that makes two writers safe on a synced folder: nothing is ever edited in place. Every vintage, run and promotion
is a new folder or file with a name nobody else can produce (timestamp + user), written to a temporary name and then
renamed. So the sync client never has to merge two versions of one file.

    <store>/
      vintages/<id>/manifest.json + data files (read-only once added)
      runs/<run_id>/run.json, forecasts.csv, pairs.csv, scorecard.csv, per_market.csv, code.patch, log.txt
      promotions/<timestamp>_<user>.json   (production = the latest one)
      standards/<timestamp>_<user>.json    (scoring standard, e.g. the cushion; the latest one applies)
      forecasts/<forecast_date>_<timestamp>_<user>/  official forecasts: client.csv, internal.csv, meta.json
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import shutil
import stat
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")


def now_stamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d-%H%M%S")


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-")[:60] or "run"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)


class StoreError(RuntimeError):
    pass


class Store:
    def __init__(self, root):
        self.root = Path(root).expanduser()
        for d in ("vintages", "runs", "promotions", "standards", "forecasts"):
            (self.root / d).mkdir(parents=True, exist_ok=True)

    # ---------- data vintages ----------
    def add_vintage(self, vid: str, files: List[Path], user: str, note: str = "", actuals: Optional[str] = None) -> Dict:
        if not ID_RE.match(vid):
            raise StoreError(f"vintage id {vid!r}: use letters, digits, '.', '_' or '-'")
        dest = self.root / "vintages" / vid
        if dest.exists():
            raise StoreError(f"vintage {vid} already exists; vintages are never replaced. Add a new id instead.")
        files = [Path(f) for f in files]
        for f in files:
            if not f.is_file():
                raise StoreError(f"not a file: {f}")
        names = [f.name for f in files]
        if len(set(names)) != len(names):
            raise StoreError("two files share a name")
        if actuals is None:
            pq = [n for n in names if n.endswith(".parquet") or n.endswith(".csv")]
            actuals = pq[0] if len(pq) == 1 else None
        tmp = dest.with_name(f".{vid}.{now_stamp()}.tmp")
        tmp.mkdir(parents=True)
        man = {"id": vid, "added_by": user, "added_at": dt.datetime.now().isoformat(timespec="seconds"), "note": note,
               "actuals_file": actuals, "files": {}}
        for f in files:
            shutil.copy2(f, tmp / f.name)
            man["files"][f.name] = {"sha256": sha256(tmp / f.name), "bytes": (tmp / f.name).stat().st_size,
                                    "source": str(f.resolve())}
        _write_json(tmp / "manifest.json", man)
        os.replace(tmp, dest)
        for p in dest.iterdir():
            p.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        return man

    def vintages(self) -> List[Dict]:
        out = []
        for d in sorted((self.root / "vintages").iterdir()):
            if d.is_dir() and not d.name.startswith(".") and (d / "manifest.json").exists():
                out.append(json.loads((d / "manifest.json").read_text()))
        return out

    def vintage_path(self, vid: str) -> Path:
        d = self.root / "vintages" / vid
        if not (d / "manifest.json").exists():
            known = ", ".join(v["id"] for v in self.vintages()) or "none yet"
            raise StoreError(f"no vintage {vid!r} (known: {known})")
        return d

    def verify_vintage(self, vid: str) -> List[str]:
        d = self.vintage_path(vid)
        man = json.loads((d / "manifest.json").read_text())
        return [n for n, meta in man["files"].items() if not (d / n).exists() or sha256(d / n) != meta["sha256"]]

    def actuals_panel(self, vid: str) -> pd.DataFrame:
        d = self.vintage_path(vid)
        man = json.loads((d / "manifest.json").read_text())
        name = man.get("actuals_file")
        if not name:
            raise StoreError(f"vintage {vid} has no actuals file (a panel with market, date, price, price_flag)")
        bad = self.verify_vintage(vid)
        if bad:
            raise StoreError(f"vintage {vid} failed its checksum for {bad}; someone changed a frozen file")
        p = d / name
        return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)

    # ---------- runs ----------
    def new_run_id(self, user: str, name: str) -> str:
        return f"{now_stamp()}_{slug(user)}_{slug(name)}"

    def save_run(self, run_id: str, meta: Dict, tables: Dict[str, pd.DataFrame], texts: Dict[str, str]) -> Path:
        dest = self.root / "runs" / run_id
        if dest.exists():
            raise StoreError(f"run {run_id} already exists")
        tmp = dest.with_name(f".{run_id}.tmp")
        tmp.mkdir(parents=True)
        for name, df in tables.items():
            df.to_csv(tmp / f"{name}.csv", index=False)
        for name, txt in texts.items():
            if txt:
                (tmp / name).write_text(txt)
        _write_json(tmp / "run.json", meta)
        os.replace(tmp, dest)
        return dest

    def runs(self) -> List[Dict]:
        out = []
        for d in sorted((self.root / "runs").iterdir()):
            if d.is_dir() and not d.name.startswith(".") and (d / "run.json").exists():
                out.append(json.loads((d / "run.json").read_text()))
        return out

    def run_dir(self, run_id: str) -> Path:
        d = self.root / "runs" / run_id
        if not (d / "run.json").exists():
            hits = [r["run_id"] for r in self.runs() if run_id in r["run_id"]]
            if len(hits) == 1:
                return self.root / "runs" / hits[0]
            raise StoreError(f"no run {run_id!r}" + (f"; did you mean one of {hits}?" if hits else ""))
        return d

    def load_run(self, run_id: str):
        d = self.run_dir(run_id)
        meta = json.loads((d / "run.json").read_text())
        pairs = pd.read_csv(d / "pairs.csv", parse_dates=["origin", "target"])
        return meta, pairs

    # ---------- production ----------
    def promote(self, run_id: str, user: str, note: str) -> Dict:
        d = self.run_dir(run_id)
        rec = {"run_id": d.name, "promoted_by": user, "promoted_at": dt.datetime.now().isoformat(timespec="seconds"),
               "note": note}
        _write_json(self.root / "promotions" / f"{now_stamp()}_{slug(user)}.json", rec)
        return rec

    def promotions(self) -> List[Dict]:
        ps = sorted((self.root / "promotions").glob("*.json"))
        return [json.loads(p.read_text()) for p in ps]

    def production(self) -> Optional[Dict]:
        ps = self.promotions()
        return ps[-1] if ps else None

    # ---------- scoring standard ----------
    def set_standard(self, cushion_pct: float, user: str, note: str) -> Dict:
        rec = {"cushion_pct": float(cushion_pct), "set_by": user,
               "set_at": dt.datetime.now().isoformat(timespec="seconds"), "note": note}
        _write_json(self.root / "standards" / f"{now_stamp()}_{slug(user)}.json", rec)
        return rec

    def standards(self) -> List[Dict]:
        return [json.loads(p.read_text()) for p in sorted((self.root / "standards").glob("*.json"))]

    def standard(self) -> Dict:
        from .scoring import CUSHION_PCT
        st = self.standards()
        return st[-1] if st else {"cushion_pct": CUSHION_PCT, "set_by": "default", "set_at": "", "note": "hub default"}

    # ---------- official forecasts ----------
    def publish_forecast(self, client: Path, user: str, note: str, vintage: str, run_id: Optional[str] = None,
                         internal: Optional[Path] = None) -> Dict:
        c = pd.read_csv(client)
        need = ["market", "forecast_date", "price_month", "target_month", "horizon_months", "forecast_ngn_per_kg",
                "lo80_ngn_per_kg", "hi80_ngn_per_kg", "lo90_ngn_per_kg", "hi90_ngn_per_kg", "latest_price_ngn_per_kg"]
        miss = [k for k in need if k not in c.columns]
        if miss:
            raise StoreError(f"client file is missing {miss}")
        fdates = sorted(c.forecast_date.astype(str).unique())
        if len(fdates) != 1:
            raise StoreError(f"client file has more than one forecast_date: {fdates}")
        self.vintage_path(vintage)
        if run_id:
            run_id = self.run_dir(run_id).name
        fid = f"{fdates[0]}_{now_stamp()}_{slug(user)}"
        dest = self.root / "forecasts" / fid
        tmp = dest.with_name(f".{fid}.tmp")
        tmp.mkdir(parents=True)
        shutil.copy2(client, tmp / "client.csv")
        if internal:
            shutil.copy2(internal, tmp / "internal.csv")
        meta = {"id": fid, "forecast_date": fdates[0], "price_month": str(c.price_month.iloc[0]), "published_by": user,
                "published_at": dt.datetime.now().isoformat(timespec="seconds"), "vintage": vintage, "run_id": run_id,
                "note": note, "client_sha256": sha256(tmp / "client.csv"), "n_markets": int(c.market.nunique())}
        _write_json(tmp / "meta.json", meta)
        os.replace(tmp, dest)
        return meta

    def forecasts(self) -> List[Dict]:
        out = []
        for d in sorted((self.root / "forecasts").iterdir()):
            if d.is_dir() and not d.name.startswith(".") and (d / "meta.json").exists():
                out.append(json.loads((d / "meta.json").read_text()))
        return sorted(out, key=lambda m: (m["forecast_date"], m["published_at"]))

    def latest_forecast(self):
        fs = self.forecasts()
        if not fs:
            return None, None
        m = fs[-1]
        return m, pd.read_csv(self.root / "forecasts" / m["id"] / "client.csv")
