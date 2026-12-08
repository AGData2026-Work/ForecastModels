"""
What does Dandume lose by having no upstream market? (owner request, 2026-11-09)

    .venv/bin/python src/dandume_upstream.py --out outputs/dandume_upstream_20261109

Dandume (Katsina) is the root of the upstream map: Biu, Giwa, Kano, Kaura Namoda and Saminaka read its price as their
upstream, and every other market chains back to it. Its own upstream_price is blank at every date, so in the GRU its
upstream channel and mask (src/data.py build_sequence, channels rel_log_upstream and upstream_mask) are zero throughout.
No retraining here; three readings of existing runs and the panel:

1. Standing. Production GRU (outputs/d75_monthly_parity_pit, retrained 6 Nov 2026) per market: MAPE, margin over the
   naive forecast (MAE, positive = model better), by horizon, all years and Oct 2024 on. Dandume's rank among 15.
2. What upstream is worth per market. The no-upstream check (outputs/d77_checks/noup, 14 Oct: every upstream price
   blank, nothing else changed) against the production run it was scored against (outputs/d75_monthly_parity_pit_20261012,
   same panel v3, same grid). Per market: change in MAE when upstream is removed (positive = upstream helped), paired
   by (origin, target), Newey-West t on target-month means. Dandume's inputs are identical in both runs, so its change
   is pure run-to-run and shared-weight noise: the control. Each market's gain is also shown net of Dandume's.
3. Could another market's price inform Dandume? Lead-lag screen on the gap-filled panel the model reads: for each other
   market c, does c's 1-month log change at the origin month add to Dandume's next h-month log change beyond
   Dandume's own last 1-month change (OLS, partial R2, Newey-West t with h - 1 lags)? Fit on targets up to Dec 2018
   (before the test years), then shown for 2019 on. Also reversed: does Dandume lead c (what the downstream markets
   get from it)?
Writes standing.csv, upstream_value.csv, upstream_value_groups.csv, leadlag.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROD = "outputs/d75_monthly_parity_pit/h{h}/predictions_paired.csv"
PROD_OCT = "outputs/d75_monthly_parity_pit_20261012/h{h}/predictions_paired.csv"
NOUP = "outputs/d77_checks/noup/h{h}/predictions_paired.csv"
PANEL = "data/panel_monthly_gapfilled_pit.parquet"
ROOT = "Dandume"
SPLIT = pd.Timestamp("2018-12-31")
LATE = pd.Timestamp("2024-10-01")


def nw_se(d: np.ndarray, lags: int) -> float:
    d = d - d.mean()
    n = len(d)
    v = d @ d / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    return float(np.sqrt(v / n))


def load(path: str, h: int) -> pd.DataFrame:
    x = pd.read_csv(path.format(h=h), parse_dates=["origin"]).query("h == @h").copy()
    x["target"] = x.origin + pd.DateOffset(months=h)
    return x


def tiers(up: pd.Series) -> dict:
    """Steps from each market to the root along the upstream map."""
    out = {}
    for m in up.index:
        k, cur = 0, m
        while isinstance(up.get(cur), str) and k < 20:
            cur, k = up[cur], k + 1
        out[m] = k if cur == ROOT else np.nan
    return out


def standing() -> pd.DataFrame:
    rows = []
    for h in (1, 3, 6):
        x = load(PROD, h)
        for per, s in [("All years", x), ("Oct 2024 on", x[x.target >= LATE])]:
            for m, g in s.groupby("market"):
                ae, an = (g.GRU - g.actual).abs(), (g.naive - g.actual).abs()
                rows.append(dict(h=h, period=per, market=m, n=len(g), mape_gru=100 * (ae / g.actual).mean(),
                                 mape_naive=100 * (an / g.actual).mean(), vs_naive_pct=100 * (1 - ae.mean() / an.mean())))
    S = pd.DataFrame(rows)
    S["rank_mape"] = S.groupby(["h", "period"]).mape_gru.rank()
    S["rank_vs_naive"] = S.groupby(["h", "period"]).vs_naive_pct.rank(ascending=False)
    return S


def upstream_value(tier: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, grp = [], []
    for h in (1, 3, 6):
        a = load(PROD_OCT, h)[["market", "origin", "target", "actual", "GRU", "naive"]]
        b = load(NOUP, h)[["market", "origin", "GRU"]].rename(columns={"GRU": "GRU_noup"})
        x = a.merge(b, on=["market", "origin"], how="inner")
        x["d"] = (x.GRU_noup - x.actual).abs() - (x.GRU - x.actual).abs()      # > 0: upstream helped
        for per, s in [("All years", x), ("Oct 2024 on", x[x.target >= LATE])]:
            root = s[s.market == ROOT]
            root_pct = 100 * root.d.mean() / (root.GRU - root.actual).abs().mean()
            for m, g in s.groupby("market"):
                dm = g.groupby("target").d.mean().sort_index().to_numpy()
                se = nw_se(dm, h - 1) if len(dm) > 2 else np.nan
                mae = (g.GRU - g.actual).abs().mean()
                rows.append(dict(h=h, period=per, market=m, tier=tier.get(m), n=len(g),
                                 mae_prod=mae, mae_noup=(g.GRU_noup - g.actual).abs().mean(),
                                 upstream_gain_pct=100 * g.d.mean() / mae, t=dm.mean() / se if se else np.nan,
                                 gain_net_of_dandume_pct=100 * g.d.mean() / mae - root_pct))
            s = s.assign(tier=s.market.map(tier))
            for name, q in [("Dandume (no upstream in either run)", s[s.market == ROOT]),
                            ("Tier 1: upstream is Dandume", s[s.tier == 1]),
                            ("Tier 2+", s[s.tier >= 2]),
                            ("All with upstream", s[s.market != ROOT])]:
                dm = q.groupby("target").d.mean().sort_index().to_numpy()
                se = nw_se(dm, h - 1)
                grp.append(dict(h=h, period=per, group=name, n=len(q),
                                upstream_gain_pct=100 * q.d.mean() / (q.GRU - q.actual).abs().mean(),
                                t=dm.mean() / se if se else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(grp)


def leadlag() -> pd.DataFrame:
    p = pd.read_parquet(PANEL)[["market", "date", "price"]]
    p["date"] = pd.to_datetime(p.date)
    w = np.log(p.pivot(index="date", columns="market", values="price"))
    r1 = w.diff()
    rows = []
    for h in (1, 3, 6):
        fwd = w.shift(-h) - w
        for lead, follow in [(c, ROOT) for c in w.columns if c != ROOT] + [(ROOT, c) for c in w.columns if c != ROOT]:
            d = pd.DataFrame({"y": fwd[follow], "own": r1[follow], "c": r1[lead]}).dropna()
            d["target"] = d.index + pd.DateOffset(months=h)
            for per, q in [("targets to Dec 2018", d[d.target <= SPLIT]), ("targets 2019 on", d[d.target > SPLIT])]:
                if len(q) < 24:
                    continue
                X0 = np.column_stack([np.ones(len(q)), q.own])
                X1 = np.column_stack([X0, q.c])
                b0 = np.linalg.lstsq(X0, q.y, rcond=None)[0]
                b1 = np.linalg.lstsq(X1, q.y, rcond=None)[0]
                e0, e1 = q.y - X0 @ b0, q.y - X1 @ b1
                # Newey-West t for the lead coefficient
                Xi = np.linalg.inv(X1.T @ X1)
                u = X1 * e1.to_numpy()[:, None]
                S = u.T @ u
                for k in range(1, h):
                    G = u[k:].T @ u[:-k]
                    S += (1 - k / h) * (G + G.T)
                V = Xi @ S @ Xi
                rows.append(dict(direction=f"{lead} -> {follow}", lead=lead, follow=follow, h=h, period=per, n=len(q),
                                 coef=b1[2], t=b1[2] / np.sqrt(V[2, 2]),
                                 partial_r2_pct=100 * (1 - (e1 @ e1) / (e0 @ e0)),
                                 corr_change=float(np.corrcoef(q.c, q.y)[0, 1])))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/dandume_upstream_20261109")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    up = pd.read_parquet(PANEL).groupby("market").upstream_market.first()
    tier = tiers(up)
    S = standing()
    U, G = upstream_value(tier)
    L = leadlag()
    S.round(3).to_csv(out / "standing.csv", index=False)
    U.round(3).to_csv(out / "upstream_value.csv", index=False)
    G.round(3).to_csv(out / "upstream_value_groups.csv", index=False)
    L.round(4).to_csv(out / "leadlag.csv", index=False)
    pd.set_option("display.width", 220)
    print("tiers:", tier)
    print(S[S.market == ROOT].round(1).to_string(index=False))
    print(S.groupby(["h", "period"])[["mape_gru", "vs_naive_pct"]].median().round(1).to_string())
    print(G.round(1).to_string(index=False))
    print(U[U.period == "All years"].pivot(index="market", columns="h", values="upstream_gain_pct").round(1).to_string())
    print(U[U.period == "Oct 2024 on"].pivot(index="market", columns="h", values="upstream_gain_pct").round(1).to_string())
    for per in ("targets to Dec 2018", "targets 2019 on"):
        q = L[(L.follow == ROOT) & (L.period == per)].pivot(index="lead", columns="h", values="t").round(1)
        print(f"lead -> Dandume, t, {per}"); print(q.to_string())
    q = L[(L.lead == ROOT) & (L.period == "targets to Dec 2018")].pivot(index="follow", columns="h", values="t").round(1)
    print("Dandume -> market, t, targets to Dec 2018"); print(q.to_string())


if __name__ == "__main__":
    main()
