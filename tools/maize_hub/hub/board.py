"""
The board: one simple, dark page that both people see. Built from the plain-English cards in the hub folder
(proposals/, experiments/, datasets/, context/decisions.md) and the flagship's scores in records/.
Rebuilt on demand (`hub board`), never edited by hand. Written to <records>/board/index.html.
"""
from __future__ import annotations

import datetime as dt
import functools
import html
import http.server
import re
import socketserver
import webbrowser
from pathlib import Path
from typing import Dict, List

import pandas as pd

from . import scoring
from .store import Store

CSS = """
:root{color-scheme:dark;--bg:#0f1115;--card:#171a20;--line:#262a33;--ink:#eceef2;--soft:#9aa1ad;--faint:#6b7280;
--acc:#6ea8fe;--ok:#4cc38a;--okb:#13291f;--no:#9aa1ad;--nob:#20242c;--wait:#f0b44c;--waitb:#33270f;--info:#8fb3e8;--infob:#17243a}
*{box-sizing:border-box;min-width:0}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif}
main{max-width:860px;margin:0 auto;padding:36px 20px 60px}
h1{font-size:26px;margin:0}h2{font-size:15px;margin:34px 0 10px;color:var(--soft);font-weight:600}
.lede{color:var(--soft);margin:4px 0 0}
.flag{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px;margin-top:22px}
.flag .name{font-size:22px;font-weight:650}.flag .when{color:var(--soft);font-size:13px}
.nums{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-top:14px}
.nums div{background:var(--bg);border-radius:8px;padding:10px 12px;font-size:13px;color:var(--soft)}
.nums b{display:block;font-size:18px;color:var(--ink);font-weight:650;white-space:nowrap}
.row{background:var(--card);border:1px solid var(--line);border-radius:10px;margin:8px 0}
.row summary{list-style:none;cursor:pointer;padding:12px 16px;display:grid;grid-template-columns:minmax(0,1fr) auto;gap:2px 12px}
.row summary::-webkit-details-marker{display:none}
.row .t{font-weight:600;grid-column:1;grid-row:1}.row .s{color:var(--soft);font-size:13.5px;grid-column:1}
.row .body{padding:0 16px 14px;color:var(--soft);font-size:14px}.row .body p{margin:6px 0}.row .body b{color:var(--ink);font-weight:600}
.chip{font-size:12px;font-weight:600;padding:2px 9px;border-radius:999px;white-space:nowrap;align-self:start;grid-column:2;grid-row:1}
.adopted,.approved{background:var(--okb);color:var(--ok)}.notadopted,.rejected{background:var(--nob);color:var(--no)}
.proposed,.waiting,.inprogress{background:var(--waitb);color:var(--wait)}.info{background:var(--infob);color:var(--info)}
.empty{color:var(--faint);font-size:14px;padding:4px 2px}
ul.dec{list-style:none;padding:0;margin:0}ul.dec li{padding:7px 0;border-bottom:1px solid var(--line);font-size:14px;color:var(--soft)}
ul.dec b{color:var(--ink);font-weight:600}
.foot{color:var(--faint);font-size:12.5px;margin-top:40px}
@media(max-width:560px){.nums{grid-template-columns:minmax(0,1fr)}}
"""


def _e(x) -> str:
    return html.escape("" if x is None else str(x))


def read_cards(folder: Path) -> List[Dict]:
    """Cards are markdown with a small key: value header between --- lines, then 'Label: text' lines."""
    out = []
    if not folder.exists():
        return out
    for p in sorted(folder.glob("*.md")):
        txt = p.read_text()
        m = re.match(r"^---\n(.*?)\n---\n(.*)$", txt, re.S)
        if not m:
            continue
        meta = {}
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
        meta["_body"] = [l.split(":", 1) if re.match(r"^[A-Z][A-Za-z ()=.0-9]{1,40}:", l) else ["", l]
                         for l in m.group(2).strip().splitlines() if l.strip()]
        out.append(meta)
    return out


def _chip(status: str) -> str:
    s = (status or "").strip()
    cls = re.sub(r"[^a-z]", "", s.lower().split()[0] if s else "")
    if s.lower().startswith("not"):
        cls = "notadopted"
    return f"<span class='chip {cls}'>{_e(s)}</span>" if s else ""


def _body(card: Dict) -> str:
    return "".join(f"<p><b>{_e(k)}:</b>{_e(v)}</p>" if k else f"<p>{_e(v)}</p>" for k, v in card["_body"])


def _flagship(store: Store) -> str:
    prod = store.production()
    if not prod:
        return "<div class=flag><div class=name>No flagship yet</div></div>"
    run = next(r for r in store.runs() if r["run_id"] == prod["run_id"])
    pairs = pd.read_csv(store.run_dir(run["run_id"]) / "pairs.csv", parse_dates=["origin", "target"])
    win = scoring.Windows(pd.Timestamp(run["windows"]["latest"]), pd.Timestamp(run["windows"]["prev"]))
    c = float(store.standard()["cushion_pct"])
    sc = scoring.scorecard(pairs, win, cushion_pct=c)
    a = sc[(sc.kind == "backtest") & (sc.window == "All years")].set_index("h")
    nums = "".join(f"<div>{h} month{'s' if h > 1 else ''} ahead<b>{a.loc[h].dir_pct:.0f}% right</b>{a.loc[h].MAPE:.1f}% typical error</div>"
                   for h in (1, 3, 6) if h in a.index)
    return (f"<div class=flag><div class=when>Flagship</div><div class=name>{_e(run['name'].replace(' (current)', ''))}</div>"
            f"<div class=when>Made flagship by {_e(prod['promoted_by'].capitalize())} on {_e(prod['promoted_at'][:10])}. Weights "
            f"{_e((run.get('weights') or '-').replace(',', ' / '))}.</div><div class=nums>{nums}</div>"
            f"<p class=lede style='font-size:13px;margin-top:10px'>Direction right and typical error since 2017, on official "
            f"FEWS NET prices only. Moves and errors under {c:g}% count as right.</p></div>")


def build(store: Store) -> Path:
    root = store.root.parent if store.root.name == "records" else store.root
    props = read_cards(root / "proposals")
    exps = sorted(read_cards(root / "experiments"), key=lambda c: (c.get("date", ""), c.get("id", "")), reverse=True)
    dsets = read_cards(root / "datasets")
    waiting = [p for p in props if p.get("status", "").lower().startswith("waiting")]
    done = [p for p in props if p not in waiting]

    def prow(p):
        who = p.get("approved_by") or p.get("waiting_for") or ""
        sub = f"{_e(p.get('from'))} · {_e(p.get('date'))}" + (f" · {_e(who)}" if who else "")
        return (f"<details class=row><summary><span class=t>{_e(p.get('id'))} · {_e(p.get('title'))}</span>{_chip(p.get('status'))}"
                f"<span class=s>{sub}</span></summary><div class=body>{_body(p)}"
                + (f"<p><b>Note:</b> {_e(p['note'])}</p>" if p.get("note") else "") + "</div></details>")

    def erow(e):
        return (f"<details class=row><summary><span class=t>{_e(e.get('title'))}</span>{_chip(e.get('status'))}"
                f"<span class=s>{_e(e.get('result'))}</span></summary><div class=body>{_body(e)}"
                f"<p style='color:var(--faint)'>{_e(e.get('id'))} · {_e(e.get('who'))} · {_e(e.get('date'))}"
                + (f" · data {_e(e['datasets'])}" if e.get("datasets") else "") + "</p></div></details>")

    def drow(d):
        return (f"<details class=row><summary><span class=t>{_e(d.get('title'))}</span><span class='chip info'>{_e(d.get('id'))}</span>"
                f"<span class=s>{_e(d.get('source'))} · {_e(d.get('covers'))}</span></summary><div class=body>{_body(d)}"
                f"<p style='color:var(--faint)'>Added by {_e(d.get('added_by'))} · {_e(d.get('date'))} · used in {_e(d.get('used_in'))}</p></div></details>")

    dec = []
    dp = root / "context" / "decisions.md"
    if dp.exists():
        for line in dp.read_text().splitlines():
            if line.startswith("- "):
                when, _, what = line[2:].partition(":")
                dec.append(f"<li><b>{_e(when)}</b>:{_e(what)}</li>")
    page = f"""<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Maize Forecast Hub</title><meta name="claude:search" content="A simple dark board for a two-person maize price forecasting team. It shows the current flagship model with its accuracy, proposals waiting for approval, a plain-English list of every experiment and its result, the datasets used, and recent decisions. Like a lightweight lab notebook and review board."><style>{CSS}</style></head><body><main>
<h1>Maize Forecast Hub</h1><p class=lede>What we forecast with, what we tried, and what we used. Kept up to date by Bukunmi's and Izzy's Claude.</p>
{_flagship(store)}
<h2>Waiting for approval</h2>{''.join(prow(p) for p in waiting) or "<p class=empty>Nothing waiting.</p>"}
<h2>Experiments ({len(exps)})</h2>{''.join(erow(e) for e in exps) or "<p class=empty>None yet.</p>"}
<h2>Datasets ({len(dsets)})</h2>{''.join(drow(d) for d in dsets) or "<p class=empty>None yet.</p>"}
<h2>Past proposals</h2>{''.join(prow(p) for p in done) or "<p class=empty>None yet.</p>"}
<h2>Decisions</h2><ul class=dec>{''.join(dec)}</ul>
<p class=foot>Updated {dt.datetime.now():%d %b %Y, %H:%M}. Giwa and Saminaka prices use AFEX data: internal to NADIH.</p>
</main></body></html>"""
    out = store.root / "board" / "index.html"
    out.parent.mkdir(exist_ok=True)
    tmp = out.with_name("index.html.tmp")
    tmp.write_text(page)
    tmp.replace(out)
    return out


def serve(folder: Path, port: int) -> None:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(folder))
    with socketserver.TCPServer(("127.0.0.1", port), handler) as httpd:
        url = f"http://127.0.0.1:{port}/"
        print(f"serving {url}  (Ctrl+C to stop)")
        webbrowser.open(url)
        httpd.serve_forever()
