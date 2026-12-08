"""
hub: one place for every maize forecast experiment.

    hub init     --user NAME --store SHARED_FOLDER --project MODEL_REPO
    hub status                                   settings, store, code state, current production
    hub sync     [-m "what I changed"]           pull the other person's code, push yours (Git underneath)
    hub branch   NAME                            start your own experiment branch exp/<you>/<NAME>
    hub data add ID FILE... [--note] [--actuals FILE]   freeze a data vintage (never edited again)
    hub data list | hub data verify ID
    hub run      NAME --forecasts CSV --vintage ID [--cmd "python ..."] [--model v8] [--weights 0.75,0.6,0.6]
                 [--param key=value ...] [--note "..."]
                                                 run (optionally), record code + data + settings, score by the standard
    hub runs                                     list every run, newest last
    hub show     RUN                             one run's scorecard
    hub compare  RUN_A RUN_B                     A against B on identical pairs, with a Diebold-Mariano p
    hub promote  RUN --note "why"                make RUN the production reference
    hub publish  CLIENT_CSV --vintage ID [--internal CSV] [--run RUN] --note "..."
                                                 put an official forecast on the landing page
    hub standard [--cushion 0.5 --note "why"]    show or change the scoring standard (re-scores every run)
    hub board    [--serve] [--port 8765]         build the leaderboard page (and open it locally)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shlex
import subprocess
import sys
from pathlib import Path

import pandas as pd

from . import board, config, gitinfo, scoring
from .store import Store, StoreError

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def _store(cfg):
    return Store(cfg["store"])


def _headline(sc: pd.DataFrame) -> pd.DataFrame:
    if sc.empty:
        return sc
    cols = ["kind", "h", "window", "n", "dir_right", "dir_pct", "MAPE", "MAE", "naive_MAPE"]
    return sc[cols].round(2)


def cmd_init(a):
    cfg = {"user": a.user, "store": str(Path(a.store).expanduser().resolve()),
           "project": str(Path(a.project).expanduser().resolve())}
    Store(cfg["store"])
    p = config.save(cfg)
    print(f"saved {p}")
    if not gitinfo.is_repo(Path(cfg["project"])):
        print(f"note: {cfg['project']} is not a Git repo; runs will be recorded without a code version")


def cmd_status(a):
    cfg = config.load()
    s = _store(cfg)
    print(f"you        {cfg['user']}\nstore      {s.root}\nproject    {cfg['project']}")
    snap = gitinfo.snapshot(Path(cfg["project"]))
    if snap.get("git"):
        ab = gitinfo.ahead_behind(Path(cfg["project"]))
        print(f"code       {snap['branch']} @ {snap['commit'][:7]}"
              f"{'  +' + str(snap['n_changed']) + ' uncommitted' if snap['dirty'] else ''}"
              f"{'' if ab is None else f'  ahead {ab[0]}, behind {ab[1]}'}")
    print(f"vintages   {len(s.vintages())}\nruns       {len(s.runs())}")
    prod = s.production()
    print(f"production {prod['run_id']} (by {prod['promoted_by']}, {prod['promoted_at']})" if prod else "production none yet")


def cmd_sync(a):
    cfg = config.load()
    gitinfo.sync(Path(cfg["project"]), a.message, a.allow_main)
    s = _store(cfg)
    print(f"store: {len(s.vintages())} vintages, {len(s.runs())} runs (the shared folder syncs itself)")


def cmd_branch(a):
    cfg = config.load()
    print("now on", gitinfo.new_branch(Path(cfg["project"]), cfg["user"], a.name))


def cmd_data(a):
    cfg = config.load()
    s = _store(cfg)
    if a.action == "add":
        man = s.add_vintage(a.id, [Path(f) for f in a.files], cfg["user"], a.note or "", a.actuals)
        print(f"added vintage {man['id']}: {', '.join(man['files'])}; actuals file: {man['actuals_file']}")
    elif a.action == "list":
        for v in s.vintages():
            print(f"{v['id']:<32} {v['added_at']}  {v['added_by']:<10} {v.get('actuals_file') or '-':<44} {v.get('note', '')}")
    elif a.action == "verify":
        bad = s.verify_vintage(a.id)
        print("checksums match" if not bad else f"CHANGED: {bad}")


def cmd_run(a):
    cfg = config.load()
    s = _store(cfg)
    project = Path(cfg["project"])
    panel = s.actuals_panel(a.vintage)              # fail early if the vintage is wrong
    log_txt = ""
    started = dt.datetime.now()
    snap = gitinfo.snapshot(project)                # code as it was when the run started
    if a.cmd:
        print(f"running in {project}: {a.cmd}")
        r = subprocess.run(a.cmd, shell=True, cwd=project, capture_output=True, text=True)
        log_txt = f"$ {a.cmd}\n--- stdout\n{r.stdout}\n--- stderr\n{r.stderr}\n--- exit {r.returncode}\n"
        sys.stdout.write(r.stdout[-3000:])
        if r.returncode != 0:
            sys.stderr.write(r.stderr[-3000:])
            raise SystemExit(f"command failed (exit {r.returncode}); nothing recorded")
    fpath = Path(a.forecasts).expanduser()
    if not fpath.is_absolute():                     # relative: where you are first, then the model repo
        fpath = (Path.cwd() / fpath) if (Path.cwd() / fpath).exists() else project / fpath
    if not fpath.exists():
        raise SystemExit(f"hub: forecast file not found: {fpath}")
    fc = scoring.load_forecasts(fpath)
    cushion = s.standard()["cushion_pct"]
    res = scoring.score_run(fc, panel, cushion)
    params = dict(kv.split("=", 1) for kv in a.param)
    run_id = s.new_run_id(cfg["user"], a.name)
    meta = {
        "run_id": run_id, "name": a.name, "user": cfg["user"], "started_at": started.isoformat(timespec="seconds"),
        "vintage": a.vintage, "model": a.model, "weights": a.weights, "params": params, "note": a.note or "",
        "cmd": a.cmd, "forecasts_source": str(fpath),
        "code": {k: v for k, v in snap.items() if k != "patch"},
        "standard": {"cushion_pct": cushion, "flat_months": "count as right",
                     "actuals": "FEWS NET observed only"},
        "score_log": res["log"],
        "windows": {"latest": str(res["windows"].latest.date()), "prev": str(res["windows"].prev.date())},
    }
    d = s.save_run(run_id, meta,
                   {"forecasts": fc, "pairs": res["pairs"], "scorecard": res["scorecard"], "per_market": res["per_market"]},
                   {"code.patch": snap.get("patch", ""), "log.txt": log_txt})
    print(f"\nrecorded {run_id}\n  {d}")
    print(f"  scored {res['log']['rows_scored']} of {res['log']['rows_in']} forecasts "
          f"(target not observed {res['log']['dropped_target_not_observed']}, "
          f"origin not observed {res['log']['dropped_origin_not_observed']})")
    if snap.get("dirty"):
        print(f"  code had {snap['n_changed']} uncommitted change(s); saved as code.patch so the run can be rebuilt")
    print(_headline(res["scorecard"]).to_string(index=False))
    prod = s.production()
    if prod and prod["run_id"] != run_id:
        _, pp = s.load_run(prod["run_id"])
        c = scoring.compare(res["pairs"], pp, res["windows"], cushion)
        print(f"\nagainst production ({prod['run_id']}), identical pairs:")
        print(c[["kind", "h", "window", "n", "dir_right_a", "dir_right_b", "d_dir_pts", "MAPE_a", "MAPE_b", "DM_p"]]
              .round(3).to_string(index=False))


def cmd_runs(a):
    s = _store(config.load())
    prod = (s.production() or {}).get("run_id")
    for r in s.runs():
        c = r.get("code", {})
        code = f"{c.get('commit', '')[:7]}{'*' if c.get('dirty') else ''}" if c.get("git") else "no-git"
        mark = "PROD " if r["run_id"] == prod else "     "
        print(f"{mark}{r['run_id']:<58} {r.get('model') or '-':<8} {r.get('weights') or '-':<14} {r['vintage']:<24} {code}")


def cmd_show(a):
    s = _store(config.load())
    d = s.run_dir(a.run)
    meta = json.loads((d / "run.json").read_text())
    print(json.dumps({k: meta[k] for k in ("run_id", "user", "model", "weights", "vintage", "params", "note")}, indent=2))
    _, pairs = s.load_run(a.run)
    win = scoring.Windows(latest=pd.Timestamp(meta["windows"]["latest"]), prev=pd.Timestamp(meta["windows"]["prev"]))
    sc = scoring.scorecard(pairs, win, cushion_pct=s.standard()["cushion_pct"])
    print(f"scored with the current standard: cushion {s.standard()['cushion_pct']:g}%")
    if a.kind:
        sc = sc[sc.kind == a.kind]
    print(_headline(sc).to_string(index=False))


def cmd_compare(a):
    s = _store(config.load())
    ma, pa = s.load_run(a.run_a)
    mb, pb = s.load_run(a.run_b)
    win = scoring.Windows(latest=pd.Timestamp(ma["windows"]["latest"]), prev=pd.Timestamp(ma["windows"]["prev"]))
    c = scoring.compare(pa, pb, win, s.standard()["cushion_pct"])
    print(f"A = {ma['run_id']}\nB = {mb['run_id']}\n(positive d_dir_pts and negative d_MAPE_pts mean A is better)")
    print(c.round(3).to_string(index=False))


def cmd_promote(a):
    cfg = config.load()
    rec = _store(cfg).promote(a.run, cfg["user"], a.note)
    print(f"production is now {rec['run_id']}")


def cmd_publish(a):
    cfg = config.load()
    m = _store(cfg).publish_forecast(Path(a.client), cfg["user"], a.note, a.vintage, a.run,
                                     Path(a.internal) if a.internal else None)
    print(f"published forecast {m['id']} ({m['n_markets']} markets, prices to {m['price_month']}); run hub board to refresh the page")


def cmd_standard(a):
    cfg = config.load()
    s = _store(cfg)
    if a.cushion is not None:
        if not a.note:
            raise SystemExit("hub: say why with --note")
        s.set_standard(a.cushion, cfg["user"], a.note)
    st = s.standard()
    print(f"cushion {st['cushion_pct']:g}% (set by {st['set_by']} {st['set_at']}: {st['note']})")
    print("flat months count as right; FEWS NET observed prices only; errors within the cushion count as 0")


def cmd_board(a):
    cfg = config.load()
    s = _store(cfg)
    out = board.build(s)
    print(f"wrote {out}")
    if a.serve:
        board.serve(out.parent, a.port)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hub", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("init"); p.add_argument("--user", required=True); p.add_argument("--store", required=True)
    p.add_argument("--project", required=True); p.set_defaults(fn=cmd_init)
    sp.add_parser("status").set_defaults(fn=cmd_status)
    p = sp.add_parser("sync"); p.add_argument("-m", "--message"); p.add_argument("--allow-main", action="store_true")
    p.set_defaults(fn=cmd_sync)
    p = sp.add_parser("branch"); p.add_argument("name"); p.set_defaults(fn=cmd_branch)
    p = sp.add_parser("data"); p.add_argument("action", choices=["add", "list", "verify"]); p.add_argument("id", nargs="?")
    p.add_argument("files", nargs="*"); p.add_argument("--note"); p.add_argument("--actuals"); p.set_defaults(fn=cmd_data)
    p = sp.add_parser("run"); p.add_argument("name"); p.add_argument("--forecasts", required=True)
    p.add_argument("--vintage", required=True); p.add_argument("--cmd"); p.add_argument("--model")
    p.add_argument("--weights"); p.add_argument("--param", action="append", default=[]); p.add_argument("--note")
    p.set_defaults(fn=cmd_run)
    sp.add_parser("runs").set_defaults(fn=cmd_runs)
    p = sp.add_parser("show"); p.add_argument("run"); p.add_argument("--kind"); p.set_defaults(fn=cmd_show)
    p = sp.add_parser("compare"); p.add_argument("run_a"); p.add_argument("run_b"); p.set_defaults(fn=cmd_compare)
    p = sp.add_parser("promote"); p.add_argument("run"); p.add_argument("--note", required=True); p.set_defaults(fn=cmd_promote)
    p = sp.add_parser("publish"); p.add_argument("client"); p.add_argument("--vintage", required=True)
    p.add_argument("--internal"); p.add_argument("--run"); p.add_argument("--note", required=True); p.set_defaults(fn=cmd_publish)
    p = sp.add_parser("standard"); p.add_argument("--cushion", type=float); p.add_argument("--note"); p.set_defaults(fn=cmd_standard)
    p = sp.add_parser("board"); p.add_argument("--serve", action="store_true"); p.add_argument("--port", type=int, default=8765)
    p.set_defaults(fn=cmd_board)
    a = ap.parse_args(argv)
    try:
        a.fn(a)
    except (StoreError, scoring.ForecastFileError, RuntimeError) as e:
        raise SystemExit(f"hub: {e}")


if __name__ == "__main__":
    main()
