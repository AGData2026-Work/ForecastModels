"""
Self-contained HTML page of the joint forecast's drivers (owner request, 2026-11-23), for showing to others.

    .venv/bin/python src/driver_view_page.py --dir outputs/driver_view_20261123 \
        --out outputs/driver_view_20261123/20261123_Augmentum_Dashboard_FEWSNET-JointForecastDrivers_v1.html

Embeds view_data.json (src/driver_view_data.py) into template.html; no data files or scripts to load.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/driver_view_20261123")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    html = (d / "template.html").read_text().replace("__DATA__", (d / "view_data.json").read_text())
    Path(a.out).write_text(html)
    print(a.out, len(html))


if __name__ == "__main__":
    main()
