"""Per-person settings: who you are, where the shared store is, where your copy of the model repo is.
Kept in ~/.maizehub.json (or the file named by MAIZEHUB_CONFIG), never in the shared store."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict

FIELDS = ("user", "store", "project")


def path() -> Path:
    return Path(os.environ.get("MAIZEHUB_CONFIG", "~/.maizehub.json")).expanduser()


def load() -> Dict[str, str]:
    p = path()
    if not p.exists():
        raise SystemExit(f"no hub settings yet ({p}). Run:  hub init --user <you> --store <shared folder> --project <model repo>")
    cfg = json.loads(p.read_text())
    missing = [f for f in FIELDS if not cfg.get(f)]
    if missing:
        raise SystemExit(f"{p} is missing {missing}; run hub init again")
    return cfg


def save(cfg: Dict[str, str]) -> Path:
    p = path()
    p.write_text(json.dumps(cfg, indent=2))
    return p
