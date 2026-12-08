"""
The hub's website: one self-contained, dark HTML page built from the store, with four tabs.

  Forecasts    (landing) the latest official forecast, one chart per market: price history, the forecast at 1, 3 and
               6 months, and the 80% / 90% ranges. Plus the accuracy of the production model.
  Experiments  every run against production, scored live with the current standard, and each run's details.
  Data         published forecasts, frozen data vintages, the scoring standard and production history.
  How to use   the plain-language guide.

Rebuilt on demand (`hub board`), never edited by hand. Written to <store>/board/index.html.
"""
from __future__ import annotations

import datetime as dt
import functools
import html
import http.server
import json
import socketserver
import webbrowser
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import scoring
from .store import Store

H = (1, 3, 6)
BLUE, ORANGE = "#338ced", "#e76624"      # dataviz reference palette, dark steps (validated on #191919)

CSS = """
:root{color-scheme:dark;--bg:#111214;--s1:#191919;--s2:#202124;--line:#2c2e33;--grid:#2a2c30;--t1:#efefef;--t2:#9c9c9c;
--t3:#6f7378;--blue:%s;--orange:%s;--acc:#7fb4f5}
*{box-sizing:border-box}html,body{margin:0;background:var(--bg);color:var(--t1);
font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif}
a{color:var(--acc);text-decoration:none}a:hover{text-decoration:underline}
.top{position:sticky;top:0;z-index:5;background:rgba(17,18,20,.94);backdrop-filter:blur(6px);border-bottom:1px solid var(--line)}
.bar{max-width:1320px;margin:0 auto;padding:12px 24px 0;display:flex;align-items:flex-end;gap:28px;flex-wrap:wrap}
.brand{padding-bottom:12px}.brand b{font-size:17px;letter-spacing:.2px}.brand span{display:block;color:var(--t2);font-size:12px}
nav{display:flex;gap:4px}nav a{color:var(--t2);padding:10px 14px;border-bottom:2px solid transparent;font-weight:600}
nav a:hover{color:var(--t1);text-decoration:none}nav a.on{color:var(--t1);border-bottom-color:var(--blue)}
main{max-width:1320px;margin:0 auto;padding:22px 24px 60px}section{display:none}section.on{display:block}
h2{font-size:18px;margin:4px 0 4px}h3{font-size:15px;margin:26px 0 8px}.sub{color:var(--t2);font-size:13px;margin:0 0 16px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin:14px 0 22px}
.kpi{background:var(--s1);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.kpi .v{font-size:26px;font-weight:650;font-variant-numeric:tabular-nums}.kpi .l{color:var(--t2);font-size:12.5px}
.legend{display:flex;gap:18px;flex-wrap:wrap;color:var(--t2);font-size:12.5px;margin:0 0 12px;align-items:center}
.sw{display:inline-block;width:18px;height:0;border-top:2px solid;vertical-align:middle;margin-right:6px}
.swb{display:inline-block;width:16px;height:10px;vertical-align:middle;margin-right:6px;border-radius:2px}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%%;border:2px solid var(--blue);vertical-align:middle;margin-right:6px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(392px,1fr));gap:14px}
.card{background:var(--s1);border:1px solid var(--line);border-radius:10px;padding:14px 14px 10px;position:relative}
.card h4{margin:0;font-size:15px}.card .meta{color:var(--t2);font-size:12px;margin:1px 0 6px}
.chip{display:inline-block;font-size:11px;font-weight:600;padding:1px 7px;border-radius:9px;background:#2b2f36;color:var(--t2);margin-left:6px}
.chip.warn{background:#3a2a12;color:#f0b760}
svg text{fill:var(--t3);font-size:10.5px;font-family:inherit}
.mini{width:100%%;border-collapse:collapse;font-size:12.5px;margin-top:4px;font-variant-numeric:tabular-nums}
.mini td,.mini th{padding:3px 4px;text-align:right;border-top:1px solid var(--line)}.mini th{color:var(--t3);font-weight:600;font-size:11.5px}
.mini td:first-child,.mini th:first-child{text-align:left}
.tip{position:absolute;pointer-events:none;background:#2a2c31;border:1px solid #3a3d44;border-radius:6px;padding:5px 8px;font-size:12px;
color:var(--t1);white-space:nowrap;display:none;z-index:3;box-shadow:0 4px 14px rgba(0,0,0,.45)}
table.t{border-collapse:collapse;background:var(--s1);border:1px solid var(--line);font-variant-numeric:tabular-nums;margin:6px 0;font-size:13px}
table.t th,table.t td{padding:6px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
table.t th{background:var(--s2);color:var(--t2);font-weight:600;font-size:12px}table.t td.l,table.t th.l{text-align:left}
tr.prod td{background:#262217}.good{color:#3ccf62;font-weight:600}.bad{color:#ff6b6b;font-weight:600}.mute{color:var(--t3)}
.tag{display:inline-block;padding:1px 7px;border-radius:9px;font-size:11px;font-weight:700;background:#24364d;color:var(--acc)}
.tag.prod{background:#4a3b0c;color:#f5d76e}.tag.dirty{background:#3d1f1f;color:#ff9a9a}
details{background:var(--s1);border:1px solid var(--line);border-radius:8px;margin:8px 0;padding:8px 14px}
summary{cursor:pointer;font-weight:600}code{font:12px ui-monospace,Menlo,monospace;background:#26282c;padding:1px 5px;border-radius:4px;color:#d6d6d6}
.note{max-width:920px;color:var(--t2);font-size:13px}.scroll{overflow-x:auto}
.steps{counter-reset:s;list-style:none;padding:0;max-width:880px}.steps li{counter-increment:s;background:var(--s1);border:1px solid var(--line);
border-radius:10px;padding:12px 16px 12px 54px;margin:10px 0;position:relative}.steps li:before{content:counter(s);position:absolute;left:16px;top:12px;
width:26px;height:26px;border-radius:50%%;background:#24364d;color:var(--acc);font-weight:700;text-align:center;line-height:26px}
.steps b{display:block;margin-bottom:2px}.foot{color:var(--t3);font-size:12px;margin-top:40px;border-top:1px solid var(--line);padding-top:12px}
""" % (BLUE, ORANGE)

JS = """
function show(id){document.querySelectorAll('section').forEach(s=>s.classList.toggle('on',s.id===id));
document.querySelectorAll('nav a').forEach(a=>a.classList.toggle('on',a.getAttribute('href')==='#'+id));}
function route(){var id=(location.hash||'#forecasts').slice(1);var el=document.getElementById(id);
if(el&&el.tagName==='SECTION'){show(id);}else if(el){var s=el.closest('section');if(s){show(s.id);if(el.tagName==='DETAILS')el.open=true;el.scrollIntoView();}}
else show('forecasts');}
window.addEventListener('hashchange',route);route();
document.querySelectorAll('.card').forEach(function(card){
  var svg=card.querySelector('svg.chart'),tip=card.querySelector('.tip'),cross=svg.querySelector('.cross');
  var pts=JSON.parse(svg.getAttribute('data-pts'));
  function move(ev){var r=svg.getBoundingClientRect(),sx=svg.viewBox.baseVal.width/r.width;var x=(ev.clientX-r.left)*sx;
    var best=null,bd=1e9;pts.forEach(function(p){var d=Math.abs(p.x-x);if(d<bd){bd=d;best=p;}});if(!best)return;
    cross.setAttribute('x1',best.x);cross.setAttribute('x2',best.x);cross.style.display='';
    tip.innerHTML=best.t;tip.style.display='block';var cr=card.getBoundingClientRect();
    var left=(best.x/sx)+(r.left-cr.left)+12;if(left+tip.offsetWidth>cr.width-6)left=left-tip.offsetWidth-24;
    tip.style.left=left+'px';tip.style.top=(r.top-cr.top+8)+'px';}
  svg.addEventListener('mousemove',move);svg.addEventListener('mouseleave',function(){tip.style.display='none';cross.style.display='none';});
});
"""


def _e(x) -> str:
    return html.escape("" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x))


def _ngn(v) -> str:
    return f"{v:,.0f}"


# ------------------------------------------------------------------ forecasts (landing)
def _nice_ticks(lo: float, hi: float, n: int = 4) -> List[float]:
    raw = (hi - lo) / n
    mag = 10 ** np.floor(np.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=raw)
    start = np.ceil(lo / step) * step
    return list(np.arange(start, hi + 1e-9, step))


def _chart(hist: pd.DataFrame, fc: pd.DataFrame, price_month: pd.Timestamp, latest: float) -> str:
    W, Hh, L, R, T, B = 380, 190, 40, 10, 10, 22
    months = pd.date_range(price_month - pd.DateOffset(months=23), price_month + pd.DateOffset(months=6), freq="MS")
    xi = {m: i for i, m in enumerate(months)}
    X = lambda m: L + (W - L - R) * xi[m] / (len(months) - 1)
    h = hist[hist.date.isin(months)].dropna(subset=["price"]).sort_values("date")
    vals = list(h.price) + list(fc.lo90_ngn_per_kg) + list(fc.hi90_ngn_per_kg) + [latest]
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.08 or 10
    lo, hi = lo - pad, hi + pad
    Y = lambda v: T + (Hh - T - B) * (1 - (v - lo) / (hi - lo))
    pts, body = [], []
    for t in _nice_ticks(lo, hi):
        body.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="var(--grid)" stroke-width="1"/>'
                    f'<text x="{L - 6}" y="{Y(t) + 3.5:.1f}" text-anchor="end">{t:,.0f}</text>')
    for m in months:
        if m.month in (1, 7):
            body.append(f'<text x="{X(m):.1f}" y="{Hh - 6}" text-anchor="middle">{m:%b %y}</text>')
    xn = X(price_month)
    body.append(f'<line x1="{xn:.1f}" x2="{xn:.1f}" y1="{T}" y2="{Hh - B}" stroke="#4a4d54" stroke-dasharray="3 3"/>')
    # ranges: zero width at the latest price, opening out to 1, 3 and 6 months
    f = fc.sort_values("horizon_months")
    tm = [pd.Timestamp(str(t) + "-01") for t in f.target_month]
    for lo_c, hi_c, op in (("lo90_ngn_per_kg", "hi90_ngn_per_kg", 0.16), ("lo80_ngn_per_kg", "hi80_ngn_per_kg", 0.28)):
        up = [(xn, Y(latest))] + [(X(m), Y(v)) for m, v in zip(tm, f[hi_c])]
        dn = [(X(m), Y(v)) for m, v in zip(tm, f[lo_c])][::-1] + [(xn, Y(latest))]
        poly = " ".join(f"{a:.1f},{b:.1f}" for a, b in up + dn)
        body.append(f'<polygon points="{poly}" fill="{ORANGE}" fill-opacity="{op}" stroke="none"/>')
    # price history: line through consecutive months; hollow dots where the price is not FEWS NET observed
    path, prev = [], None
    for r in h.itertuples():
        i = xi[r.date]
        path.append(("M" if prev is None or i != prev + 1 else "L") + f"{X(r.date):.1f},{Y(r.price):.1f}")
        prev = i
    body.append(f'<path d="{" ".join(path)}" fill="none" stroke="{BLUE}" stroke-width="2" stroke-linejoin="round"/>')
    names = {"filled_standin": "stand-in", "filled_direct": "stand-in (direct)", "filled_interpolated": "interpolated"}
    for r in h.itertuples():
        obs = r.price_flag == "observed"
        if not obs:
            body.append(f'<circle cx="{X(r.date):.1f}" cy="{Y(r.price):.1f}" r="3.5" fill="var(--s1)" stroke="{BLUE}" stroke-width="2"/>')
        lab = "FEWS NET observed" if obs else names.get(r.price_flag, r.price_flag)
        pts.append({"x": round(X(r.date), 1), "t": f"<b>{r.date:%b %Y}</b><br>{_ngn(r.price)} NGN/kg<br><span style='color:#9c9c9c'>{lab}</span>"})
    # forecast
    fl = [f"M{xn:.1f},{Y(latest):.1f}"] + [f"L{X(m):.1f},{Y(v):.1f}" for m, v in zip(tm, f.forecast_ngn_per_kg)]
    body.append(f'<path d="{" ".join(fl)}" fill="none" stroke="{ORANGE}" stroke-width="2" stroke-dasharray="5 3"/>')
    for m, r in zip(tm, f.itertuples()):
        body.append(f'<circle cx="{X(m):.1f}" cy="{Y(r.forecast_ngn_per_kg):.1f}" r="4.5" fill="{ORANGE}" stroke="var(--s1)" stroke-width="2"/>')
        ch = 100 * (r.forecast_ngn_per_kg / latest - 1)
        pts.append({"x": round(X(m), 1), "t": f"<b>{m:%b %Y}</b> &middot; {r.horizon_months} month{'s' if r.horizon_months > 1 else ''} ahead"
                                              f"<br>Forecast {_ngn(r.forecast_ngn_per_kg)} NGN/kg ({ch:+.1f}%)"
                                              f"<br><span style='color:#9c9c9c'>80%: {_ngn(r.lo80_ngn_per_kg)}&ndash;{_ngn(r.hi80_ngn_per_kg)}"
                                              f" &middot; 90%: {_ngn(r.lo90_ngn_per_kg)}&ndash;{_ngn(r.hi90_ngn_per_kg)}</span>"})
    body.append(f'<line class="cross" x1="0" x2="0" y1="{T}" y2="{Hh - B}" stroke="#8a8f98" stroke-width="1" style="display:none"/>')
    return (f'<svg class="chart" viewBox="0 0 {W} {Hh}" width="100%" role="img" aria-label="price history and forecast" '
            f"data-pts='{_e(json.dumps(pts))}'>" + "".join(body) + "</svg>")


def _forecasts_section(store: Store, kpis: str) -> str:
    meta, c = store.latest_forecast()
    if meta is None:
        return "<h2>Forecasts</h2><p class=sub>No official forecast published yet. Publish one with <code>hub publish</code>.</p>"
    panel = store.actuals_panel(meta["vintage"]).copy()
    panel["date"] = pd.to_datetime(panel["date"])
    pm = pd.Timestamp(meta["price_month"] + "-01")
    fdate = pd.Timestamp(meta["forecast_date"])
    cards = []
    for mkt in c.drop_duplicates("market").market:
        f = c[c.market == mkt].sort_values("horizon_months")
        first = f.iloc[0]
        latest = float(first.latest_price_ngn_per_kg)
        hist = panel[panel.market == mkt][["date", "price", "price_flag"]]
        src = str(first.get("latest_price_source", "FEWS NET"))
        chips = ""
        if not src.startswith("FEWS NET"):
            chips += "<span class='chip warn' title='No FEWS NET price for this market since Jan 2025; the latest price is a stand-in'>stand-in price</span>"
        if str(first.get("gru_only", "False")) == "True":
            chips += "<span class=chip>model only, no analyst forecast</span>"
        if str(first.get("from_earlier_month", "False")) == "True":
            chips += "<span class='chip warn'>kept from earlier month</span>"
        rows = "".join(
            f"<tr><td>{int(r.horizon_months)} mo</td><td>{pd.Timestamp(str(r.target_month) + '-01'):%b %Y}</td>"
            f"<td><b>{_ngn(r.forecast_ngn_per_kg)}</b></td><td>{100 * (r.forecast_ngn_per_kg / latest - 1):+.1f}%</td>"
            f"<td class=mute>{_ngn(r.lo80_ngn_per_kg)}&ndash;{_ngn(r.hi80_ngn_per_kg)}</td></tr>" for r in f.itertuples())
        state = _e(first.state) + " &middot; " if "state" in f.columns else ""
        cards.append(f"<div class=card><h4>{_e(mkt)}{chips}</h4><div class=meta>{state}latest price "
                     f"{_ngn(latest)} NGN/kg ({pm:%b %Y}, {_e(src)})</div>{_chart(hist, f, pm, latest)}<div class=tip></div>"
                     f"<table class=mini><tr><th>Ahead</th><th>Month</th><th>Forecast</th><th>Change</th><th>80% range</th></tr>{rows}</table></div>")
    cols = [k for k in ["market", "state", "horizon_months", "target_month", "forecast_ngn_per_kg", "lo80_ngn_per_kg", "hi80_ngn_per_kg",
                        "lo90_ngn_per_kg", "hi90_ngn_per_kg", "latest_price_ngn_per_kg", "latest_price_source", "gru_only",
                        "from_earlier_month", "note"] if k in c.columns]

    def cell(v):
        if isinstance(v, float) and not np.isnan(v):
            return f"<td>{v:,.2f}</td>"
        return f"<td class=l>{_e(v)}</td>"
    trs = "".join("<tr>" + "".join(cell(v) for v in r) + "</tr>" for r in c[cols].itertuples(index=False))
    table = (f"<details><summary>All forecasts as a table ({len(c)} rows, the client file)</summary><div class=scroll><table class=t><tr>"
             + "".join(f"<th class=l>{_e(k)}</th>" for k in cols) + f"</tr>{trs}</table></div></details>")
    rn = next((r["name"] for r in store.runs() if r["run_id"] == meta.get("run_id")), meta.get("run_id"))
    run_link = f" Model: <a href='#{_e(meta['run_id'])}'>{_e(rn)}</a>." if meta.get("run_id") else ""
    return f"""<h2>Maize price forecasts, {fdate:%d %B %Y}</h2>
<p class=sub>Wholesale white maize, NGN per kg, built from {pm:%B %Y} prices for {meta['n_markets']} markets.{run_link}
Published by {_e(meta['published_by'])} on {_e(meta['published_at'][:10])}.</p>
<div class=legend><span><span class=sw style="border-color:{BLUE}"></span>Price so far</span>
<span><span class=dot></span>Not an official FEWS NET price (stand-in or filled)</span>
<span><span class=sw style="border-color:{ORANGE};border-top-style:dashed"></span>Forecast, 1, 3 and 6 months ahead</span>
<span><span class=swb style="background:{ORANGE};opacity:.5"></span>80% range</span>
<span><span class=swb style="background:{ORANGE};opacity:.22"></span>90% range</span>
<span class=mute>Hover a chart for values.</span></div>
<div class=grid>{''.join(cards)}</div>
<h3>How accurate is this?</h3>{kpis}
<h3>Table view</h3>{table}"""


def _kpis(prod_run: Dict, prod_sc: pd.DataFrame, cushion: float) -> str:
    def get(kind, h, window):
        x = prod_sc[(prod_sc.kind == kind) & (prod_sc.h == h) & (prod_sc.window == window)]
        return x.iloc[0] if len(x) else None
    a1, a3, a6 = (get("backtest", h, "All years") for h in H)
    two = [w for w in prod_sc.window.unique() if "-" in w]
    rt = get("realtime", 1, two[0]) if two else None
    tiles = []
    if a1 is not None:
        tiles.append((f"{a1.dir_pct:.1f}%", f"Direction right, 1 month ahead, 2017&ndash;2026 backtest ({int(a1.n):,} forecasts)"))
    if rt is not None:
        tiles.append((f"{int(rt.dir_right)} of {int(rt.n)}", f"Direction right, {two[0]}, as published or replayed on the day"))
    if a1 is not None:
        tiles.append((f"{a1.MAPE:.1f}%", f"Typical error (MAPE), 1 month ahead; doing nothing: {a1.naive_MAPE:.1f}%"))
    if a3 is not None and a6 is not None:
        tiles.append((f"{a3.dir_pct:.0f}% &middot; {a6.dir_pct:.0f}%", "Direction right at 3 and 6 months ahead, backtest"))
    t = "".join(f"<div class=kpi><div class=v>{v}</div><div class=l>{l}</div></div>" for v, l in tiles)
    return (f"<div class=kpis>{t}</div><p class=note style='margin-top:-10px'>Accuracy of the production model "
            f"(<a href='#{_e(prod_run['run_id'])}'>{_e(prod_run['name'])}</a>) on official FEWS NET prices only, with the "
            f"{cushion:g}% cushion: a move under {cushion:g}% counts as direction right, an error within {cushion:g}% counts as 0.</p>")


# ------------------------------------------------------------------ experiments
def _fmt_dir(r) -> str:
    return f"{int(r.dir_right)}/{int(r.n)} <span class=mute>({r.dir_pct:.0f}%)</span>"


def _delta(v, better_if_positive: bool, unit: str = "") -> str:
    if pd.isna(v):
        return "<span class=mute>n/a</span>"
    good = (v > 0) == better_if_positive
    cls = "mute" if abs(v) < 1e-9 else ("good" if good else "bad")
    return f"<span class={cls}>{v:+.1f}{unit}</span>"


def _code_tag(c: Dict) -> str:
    if not c.get("git"):
        return "<span class=mute>no git</span>"
    t = f"<code>{_e(c['commit'][:7])}</code> {_e(c.get('branch'))}"
    if c.get("dirty"):
        t += f" <span class='tag dirty' title='uncommitted changes saved in code.patch'>+{c.get('n_changed', 0)} uncommitted</span>"
    return t


def _leader_table(kind, runs, cards, comps, prod_id, win) -> str:
    l2 = f"{win.prev:%b}-{win.latest:%b %Y}"
    hs = [h for h in H if any(((c.kind == kind) & (c.h == h)).any() for c in cards.values())]
    head = ("<tr><th class=l rowspan=2>Run</th><th class=l rowspan=2>Who</th><th class=l rowspan=2>Model / weights</th>"
            + "".join(f"<th colspan=4>{h} month{'s' if h > 1 else ''} ahead</th>" for h in hs) + "</tr><tr>"
            + "".join(f"<th>Direction {l2}</th><th>MAPE {l2}</th><th>Direction all years</th><th>vs production, all years</th>"
                      for _ in hs) + "</tr>")
    body = []
    for r in runs:
        sc = cards[r["run_id"]]
        sc = sc[sc.kind == kind]
        if sc.empty:
            continue
        cells = []
        for h in hs:
            s = sc[sc.h == h].set_index("window")
            if s.empty:
                cells += ["<td class=mute>n/a</td>"] * 4
                continue
            cells.append(f"<td>{_fmt_dir(s.loc[l2])}</td>" if l2 in s.index else "<td class=mute>n/a</td>")
            cells.append(f"<td>{s.loc[l2].MAPE:.2f}%</td>" if l2 in s.index else "<td class=mute>n/a</td>")
            cells.append(f"<td>{s.loc['All years'].dir_pct:.1f}%</td>" if "All years" in s.index else "<td class=mute>n/a</td>")
            c = comps.get(r["run_id"])
            if r["run_id"] == prod_id:
                cells.append("<td class=mute>production</td>")
            elif c is None or c.empty:
                cells.append("<td class=mute>n/a</td>")
            else:
                cc = c[(c.kind == kind) & (c.h == h) & (c.window == "All years")]
                if cc.empty:
                    cells.append("<td class=mute>no shared pairs</td>")
                else:
                    x = cc.iloc[0]
                    p = "" if pd.isna(x.DM_p) else f" <span class=mute>p={x.DM_p:.2f}</span>"
                    cells.append(f"<td title='n={int(x.n)} identical pairs'>dir {_delta(x.d_dir_pts, True, 'pt')} &middot; "
                                 f"MAPE {_delta(x.d_MAPE_pts, False, 'pt')}{p}</td>")
        mw = " / ".join(x for x in [r.get("model") or "", r.get("weights") or ""] if x) or "-"
        tag = " <span class='tag prod'>PRODUCTION</span>" if r["run_id"] == prod_id else ""
        cls = " class=prod" if r["run_id"] == prod_id else ""
        body.append(f"<tr{cls}><td class=l><a href='#{_e(r['run_id'])}'>{_e(r['name'])}</a>{tag}</td>"
                    f"<td class=l>{_e(r['user'])}</td><td class=l>{_e(mw)}</td>{''.join(cells)}</tr>")
    return f"<div class=scroll><table class=t>{head}{''.join(body)}</table></div>" if body else ""


def _run_detail(r: Dict, sc: pd.DataFrame, pm: pd.DataFrame) -> str:
    c = r.get("code", {})
    meta = [("Run id", f"<code>{_e(r['run_id'])}</code>"), ("Who / when", f"{_e(r['user'])}, {_e(r['started_at'])}"),
            ("Code", _code_tag(c)), ("Data vintage", f"<code>{_e(r['vintage'])}</code>"),
            ("Model / weights", _e(f"{r.get('model') or '-'} / {r.get('weights') or '-'}")),
            ("Params", _e(json.dumps(r.get("params") or {}))), ("Command", f"<code>{_e(r.get('cmd') or '-')}</code>"),
            ("Scored", _e(f"{r['score_log']['rows_scored']} of {r['score_log']['rows_in']} forecasts (target not observed "
                          f"{r['score_log']['dropped_target_not_observed']}, origin not observed "
                          f"{r['score_log']['dropped_origin_not_observed']})")),
            ("Note", _e(r.get("note")))]
    mt = "<table class=t>" + "".join(f"<tr><th class=l>{k}</th><td class=l style='white-space:normal'>{v}</td></tr>" for k, v in meta) + "</table>"
    st = "<div class=scroll><table class=t><tr>" + "".join(f"<th>{x}</th>" for x in
         ["Kind", "Ahead", "Window", "n", "Dir right", "Dir %", "Strict %", "Flat", "MAPE %", "MAE", "No-change MAPE %"]) + "</tr>"
    for x in sc.itertuples():
        st += (f"<tr><td class=l>{x.kind}</td><td>{x.h}</td><td class=l>{_e(x.window)}</td><td>{x.n}</td><td>{x.dir_right}</td>"
               f"<td>{x.dir_pct:.1f}</td><td>{x.dir_strict_pct:.1f}</td><td>{x.n_flat}</td><td>{x.MAPE:.2f}</td>"
               f"<td>{x.MAE:.1f}</td><td>{x.naive_MAPE:.2f}</td></tr>")
    st += "</table></div>"
    pmt = ""
    w = pm[pm.window == "All years"] if not pm.empty else pm
    if not w.empty:
        piv = w.pivot_table(index="market", columns=["kind", "h"], values=["dir_pct", "MAPE"])
        cols = sorted({(k, h) for _, k, h in piv.columns})
        pmt = ("<h3>Per market, all years (direction % / MAPE %)</h3><div class=scroll><table class=t><tr><th class=l>Market</th>"
               + "".join(f"<th>{k} {h} mo</th>" for k, h in cols) + "</tr>")
        for mkt, row in piv.iterrows():
            pmt += f"<tr><td class=l>{_e(mkt)}</td>" + "".join(
                f"<td>{row[('dir_pct', k, h)]:.0f}% / {row[('MAPE', k, h)]:.1f}%</td>" if pd.notna(row.get(('dir_pct', k, h)))
                else "<td class=mute>n/a</td>" for k, h in cols) + "</tr>"
        pmt += "</table></div>"
    return (f"<details id='{_e(r['run_id'])}'><summary>{_e(r['name'])} <span class=mute>({_e(r['user'])}, {_e(r['started_at'][:10])})</span>"
            f"</summary>{mt}<h3>Scorecard</h3>{st}{pmt}</details>")


GUIDE = """
<h2>How to use the hub</h2>
<p class=sub>Four tabs at the top. You only need the first one to read the forecast.</p>
<ol class=steps>
<li><b>Forecasts: what we think prices will do</b>One chart per market. The blue line is the price so far. The orange
dashed line is where we think it goes 1, 3 and 6 months from now, and the orange shading shows how sure we are: the
price should land inside the darker band about 8 times in 10, and inside the lighter band about 9 times in 10.
Hover a chart to read the numbers. A hollow dot or an amber "stand-in price" label means that price is not an
official FEWS NET price.</li>
<li><b>Experiments: is anything better than what we publish?</b>Every model anyone has tried, side by side with the
one we publish (marked PRODUCTION). Green means better than production and red means worse, compared on exactly the
same forecasts. A small p (under 0.05) means the difference is unlikely to be luck. Click a name for its full scorecard.</li>
<li><b>Data: what everything was built from</b>Each official forecast, each frozen copy of the price data
("vintage"), the scoring rule in force, and who made which model production and why. Nothing here is ever
overwritten, so any number can be traced back.</li>
<li><b>Trying something new (analysts)</b>Ask Claude to do it for you, or type:
<code>hub sync</code> to get the latest code, <code>hub branch my-idea</code> to start your own copy,
<code>hub run "my idea" --forecasts my_file.csv --vintage &lt;vintage&gt;</code> to record and score it, then
<code>hub board</code> to refresh this page. Your run appears under Experiments for everyone.</li>
<li><b>Making a change official (owner)</b><code>hub promote &lt;run&gt; --note "why"</code> makes a run the production
model. <code>hub publish &lt;client file&gt; --vintage &lt;vintage&gt; --note "..."</code> puts a new forecast on the
front page. Both are recorded under Data.</li>
</ol>
<p class=note>Every number on this site uses one rule: official FEWS NET prices only; a price move smaller than the
cushion counts as a correct direction; an error within the cushion counts as zero. Change it only with
<code>hub standard --cushion &lt;value&gt; --note "why"</code>, which re-scores everything.</p>
"""


def build(store: Store) -> Path:
    runs = store.runs()
    prod = store.production()
    prod_id = prod["run_id"] if prod else None
    cushion = float(store.standard()["cushion_pct"])
    ref = next((r for r in runs if r["run_id"] == prod_id), runs[-1] if runs else None)
    win = scoring.Windows(latest=pd.Timestamp(ref["windows"]["latest"]), prev=pd.Timestamp(ref["windows"]["prev"])) if ref else None
    cards, pms, pairs = {}, {}, {}
    for r in runs:
        pairs[r["run_id"]] = pd.read_csv(store.run_dir(r["run_id"]) / "pairs.csv", parse_dates=["origin", "target"])
        cards[r["run_id"]] = scoring.scorecard(pairs[r["run_id"]], win, cushion_pct=cushion)
        pms[r["run_id"]] = scoring.scorecard(pairs[r["run_id"]], win, by_market=True, cushion_pct=cushion)
    comps = {r["run_id"]: scoring.compare(pairs[r["run_id"]], pairs[prod_id], win, cushion)
             for r in runs if prod_id and r["run_id"] != prod_id}
    kinds = [k for k in scoring.KINDS if any((cards[r["run_id"]].kind == k).any() for r in runs)]
    labels = {"backtest": "Backtests (walk-forward, every month since 2017)",
              "realtime": "Real time (as published, or replayed with only what was known on the day)"}
    exp = "".join(f"<h3>{labels[k]}</h3>{_leader_table(k, runs, cards, comps, prod_id, win)}" for k in kinds)
    exp_sec = (f"<h2>Experiments</h2><p class=sub>{len(runs)} runs, newest last, scored live with the current standard "
               f"({cushion:g}% cushion). \"vs production\" uses identical forecasts only: green is better than production, red is worse; "
               f"p is a Diebold-Mariano test on absolute error (n/a with fewer than 8 target months).</p>"
               f"{exp or '<p>No runs yet.</p>'}<h3>Run details</h3>"
               + "".join(_run_detail(r, cards[r['run_id']], pms[r['run_id']]) for r in reversed(runs)))
    kp = _kpis(ref, cards[prod_id], cushion) if prod_id else ""
    fc_sec = _forecasts_section(store, kp)

    def t(rows, heads):
        return ("<div class=scroll><table class=t><tr>" + "".join(f"<th class=l>{x}</th>" for x in heads) + "</tr>"
                + "".join("<tr>" + "".join(f"<td class=l style='white-space:normal'>{v}</td>" for v in r) + "</tr>" for r in rows)
                + "</table></div>")
    data_sec = ("<h2>Data and decisions</h2><p class=sub>Nothing on this tab is ever overwritten: every item is a new, dated record.</p>"
                "<h3>Official forecasts</h3>" + t([(f"<code>{_e(m['id'])}</code>", _e(m['forecast_date']), _e(m['price_month']), m['n_markets'],
                                                    _e(m['published_by']), f"<code>{_e(m['vintage'])}</code>", _e(m.get('note')))
                                                   for m in reversed(store.forecasts())],
                                                  ["Id", "Forecast date", "Prices to", "Markets", "By", "Data vintage", "Note"])
                + "<h3>Production history</h3>" + t([(_e(p['promoted_at']), _e(p['promoted_by']), f"<a href='#{_e(p['run_id'])}'>{_e(p['run_id'])}</a>",
                                                      _e(p['note'])) for p in reversed(store.promotions())], ["When", "Who", "Run", "Why"])
                + "<h3>Scoring standard</h3>" + t([(_e(s['set_at']), _e(s['set_by']), f"{s['cushion_pct']:g}%", _e(s['note']))
                                                   for s in reversed(store.standards())], ["When", "Who", "Cushion", "Why"])
                + "<h3>Data vintages</h3>" + t([(f"<code>{_e(v['id'])}</code>", _e(v['added_by']), _e(v['added_at']), _e(v.get('actuals_file')),
                                                 _e(v.get('note'))) for v in store.vintages()], ["Id", "Added by", "When", "Price file", "Note"]))
    page = f"""<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Maize Forecast Hub</title><meta name="claude:search" content="A dark, tabbed dashboard of monthly wholesale maize price forecasts for Nigerian markets. The landing tab shows one chart per market with price history, forecasts one, three and six months ahead, and shaded uncertainty ranges; other tabs compare model experiments, list data versions and explain how to use the hub. Similar to a forecasting leaderboard or a market price outlook."><style>{CSS}</style></head><body>
<div class=top><div class=bar><div class=brand><b>Maize Forecast Hub</b><span>FEWS NET joint forecast &middot; production: {_e(ref['name'] if ref else 'none')}</span></div>
<nav><a href="#forecasts">Forecasts</a><a href="#experiments">Experiments</a><a href="#data">Data</a><a href="#guide">How to use</a></nav></div></div>
<main><section id=forecasts>{fc_sec}</section><section id=experiments>{exp_sec}</section><section id=data>{data_sec}</section>
<section id=guide>{GUIDE}</section>
<div class=foot>Built by Claude from the shared hub folder on {dt.datetime.now():%d %b %Y at %H:%M}. Ask Claude to refresh it after a new
run or forecast, or run <code>hub board</code>. Giwa and Saminaka prices are stand-ins built partly from AFEX data: internal to the
NADIH team, do not share outside it.</div>
</main><script>{JS}</script></body></html>"""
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
