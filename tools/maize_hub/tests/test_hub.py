import json
import os
import stat
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hub import scoring
from hub.store import Store, StoreError


def panel():
    rows = []
    for m in ("A", "B"):
        for i, d in enumerate(pd.date_range("2025-01-01", "2026-10-01", freq="MS")):
            rows.append(dict(market=m, date=d, price=100 + i, price_flag="observed"))
    p = pd.DataFrame(rows)
    p.loc[(p.market == "B") & (p.date == "2026-10-01"), "price_flag"] = "filled_standin"
    p.loc[(p.market == "A") & (p.date == "2026-06-01"), "price_flag"] = "filled_interpolated"
    return p


def test_metrics_cushion_and_flat_months():
    # actual flat (move 0.05% < 0.1%): counts right whatever the forecast says; error within 0.1% of actual counts as 0
    m = scoring.metrics(forecast=[99.0, 110.0, 100.95], actual=[100.05, 105.0, 101.0], origin_price=[100.0, 100.0, 100.0])
    assert m["dir_right"] == 3 and m["n_flat"] == 1
    assert m["dir_strict_pct"] == pytest.approx(100 * 2 / 3)    # flat month is wrong under strict
    e = np.array([1.05, 5.0, 0.05]); y = np.array([100.05, 105.0, 101.0])
    assert m["MAE"] == pytest.approx(np.where(e <= 0.005 * y, 0, e).mean())   # 0.5%: inside counts 0, outside in full
    m1 = scoring.metrics([99.0, 110.0, 100.95], [100.05, 105.0, 101.0], [100.0] * 3, cushion_pct=0.1)
    assert m1["MAE"] == pytest.approx(np.where(e <= 0.001 * y, 0, e).mean())


def test_only_fews_net_observed_is_scored():
    f = pd.DataFrame(dict(market=["A", "B", "A", "A"], origin=["2026-09-01", "2026-09-01", "2026-05-01", "2026-06-01"],
                          h=[1, 1, 1, 1], origin_price=[120, 120, 116, 117], forecast=[121, 121, 118, 118]))
    pairs, log = scoring.attach_actuals(scoring.load_forecasts(f), scoring.observed_prices(panel()))
    # B Oct target is a stand-in; A May->Jun target interpolated; A Jun origin interpolated
    assert log == {"rows_in": 4, "dropped_target_not_observed": 2, "dropped_origin_not_observed": 1, "rows_scored": 1}
    assert pairs.market.tolist() == ["A"] and pairs.target.iloc[0] == pd.Timestamp("2026-10-01")


def test_origin_observed_override_blank_falls_back():
    f = pd.DataFrame(dict(market=["A", "A"], origin=["2026-06-01", "2026-08-01"], h=[1, 1], origin_price=[117, 119],
                          forecast=[118, 120], origin_observed=[True, None]))
    pairs, log = scoring.attach_actuals(scoring.load_forecasts(f), scoring.observed_prices(panel()))
    assert log["rows_scored"] == 2


def test_bad_files_are_refused():
    base = dict(market=["A"], origin=["2026-01-01"], h=[1], origin_price=[100], forecast=[101])
    with pytest.raises(scoring.ForecastFileError, match="missing"):
        scoring.load_forecasts(pd.DataFrame({k: v for k, v in base.items() if k != "forecast"}))
    with pytest.raises(scoring.ForecastFileError, match="duplicate"):
        scoring.load_forecasts(pd.concat([pd.DataFrame(base)] * 2))
    with pytest.raises(scoring.ForecastFileError, match="kind"):
        scoring.load_forecasts(pd.DataFrame({**base, "kind": ["guess"]}))
    with pytest.raises(scoring.ForecastFileError, match="blank"):
        scoring.load_forecasts(pd.DataFrame({**base, "forecast": [None]}))


def test_compare_uses_identical_pairs_only():
    p = panel()
    win = scoring.Windows.from_obs(scoring.observed_prices(p))
    fa = pd.DataFrame(dict(market=["A", "A"], origin=["2026-08-01", "2026-09-01"], h=[1, 1], origin_price=[119, 120],
                           forecast=[121, 121]))
    fb = fa.iloc[[1]].assign(forecast=119)
    a = scoring.score_run(fa, p)["pairs"]; b = scoring.score_run(fb, p)["pairs"]
    c = scoring.compare(a, b, win)
    allr = c[c.window == "All years"].iloc[0]
    assert allr.n == 1 and allr.dir_right_a == 1 and allr.dir_right_b == 0


def test_store_vintages_are_immutable_and_runs_unique(tmp_path):
    s = Store(tmp_path / "store")
    src = tmp_path / "panel.parquet"
    panel().to_parquet(src)
    s.add_vintage("v1", [src], "me", "first")
    with pytest.raises(StoreError, match="never replaced"):
        s.add_vintage("v1", [src], "me")
    f = s.vintage_path("v1") / "panel.parquet"
    assert not (f.stat().st_mode & stat.S_IWUSR)
    assert s.verify_vintage("v1") == []
    os.chmod(f, 0o644); f.write_bytes(b"tampered")
    with pytest.raises(StoreError, match="checksum"):
        s.actuals_panel("v1")
    s.save_run("r1", {"run_id": "r1"}, {}, {})
    with pytest.raises(StoreError):
        s.save_run("r1", {"run_id": "r1"}, {}, {})


def test_production_is_latest_promotion(tmp_path):
    s = Store(tmp_path / "store")
    for r in ("r1", "r2"):
        s.save_run(r, {"run_id": r}, {}, {})
    s.promote("r1", "me", "first")
    (tmp_path / "store" / "promotions" / "20991231-000000_you.json").write_text(
        json.dumps({"run_id": "r2", "promoted_by": "you", "promoted_at": "x", "note": "later"}))
    assert s.production()["run_id"] == "r2"


def test_standard_and_official_forecast(tmp_path):
    s = Store(tmp_path / "store")
    assert s.standard()["cushion_pct"] == 0.5
    s.set_standard(0.1, "me", "tighter")
    assert s.standard()["cushion_pct"] == 0.1
    src = tmp_path / "panel.parquet"; panel().to_parquet(src); s.add_vintage("v1", [src], "me")
    c = pd.DataFrame(dict(market=["A", "A"], forecast_date="2026-11-15", price_month="2026-10", target_month=["2026-11", "2027-01"],
                          horizon_months=[1, 3], forecast_ngn_per_kg=[1, 2], lo80_ngn_per_kg=1, hi80_ngn_per_kg=2,
                          lo90_ngn_per_kg=1, hi90_ngn_per_kg=2, latest_price_ngn_per_kg=1))
    c.to_csv(tmp_path / "client.csv", index=False)
    m = s.publish_forecast(tmp_path / "client.csv", "me", "first", "v1")
    meta, df = s.latest_forecast()
    assert meta["id"] == m["id"] and len(df) == 2 and meta["n_markets"] == 1
    c.drop(columns=["lo90_ngn_per_kg"]).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(StoreError, match="missing"):
        s.publish_forecast(tmp_path / "bad.csv", "me", "x", "v1")
