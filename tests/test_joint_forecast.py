"""Joint forecast combination (src/joint_forecast.py)."""
import numpy as np
import pandas as pd
import pytest

import joint_forecast as jf
from joint_forecast import combine


@pytest.fixture
def even_weights():
    old = dict(jf.ANALYST_WEIGHT)
    jf.set_weights(0.5, 0.5, 0.5)
    yield
    jf.ANALYST_WEIGHT.update(old)


def test_owner_weights_are_the_default():
    assert jf.ANALYST_WEIGHT == {1: 0.75, 3: 0.50, 6: 0.25}   # D-83, 2026-11-30


def test_combine_is_geometric_mean_when_origin_prices_agree(even_weights):
    p0 = pd.Series([300.0, 300.0])
    out = combine(pd.Series([330.0, 270.0]), p0, pd.Series([300.0, 300.0]), p0, 1)
    assert np.allclose(out, np.sqrt([330.0 * 300.0, 270.0 * 300.0]))


def test_combine_keeps_each_models_change_and_starts_from_our_price():
    # ours: 300 -> 330 (+10%); his: 320 -> 352 (+10%) from a different origin price; joint = 300 x 1.10 at any weight
    for h in (1, 3, 6):
        out = combine(pd.Series([330.0]), pd.Series([300.0]), pd.Series([352.0]), pd.Series([320.0]), h)
        assert np.isclose(out.iloc[0], 330.0)


def test_owner_weights_by_horizon():
    # GRU +10%, analyst -10%, same origin 300: joint = 300 x 1.1^(1-w) x 0.9^w
    g, a, p0 = pd.Series([330.0] * 3), pd.Series([270.0] * 3), pd.Series([300.0] * 3)
    out = combine(g, p0, a, p0, pd.Series([1, 3, 6]))
    exp = [300 * 1.1 ** (1 - w) * 0.9 ** w for w in (0.75, 0.5, 0.25)]
    assert np.allclose(out, exp)


def test_combine_requires_horizon():
    with pytest.raises(ValueError):
        combine(pd.Series([1.0]), pd.Series([1.0]), pd.Series([1.0]), pd.Series([1.0]))


def _live_row(**kw):
    r = dict(market="Biu", origin=pd.Timestamp("2026-10-01"), h=1, origin_price_gru=300.0, origin_price_analyst=300.0,
             origin_price_gap_pct=0.0, gru=310.0, inflation_adjusted=305.0, joint=306.2, lo80=280.0, hi80=330.0,
             lo90=270.0, hi90=340.0, range_method="own market", n_past_misses=120, note="")
    r.update(kw)
    return r


def test_client_file_columns_dates_and_flags(tmp_path):
    panel = pd.DataFrame({"market": ["Biu", "Giwa"], "date": pd.to_datetime(["2026-10-01"] * 2), "state": ["Borno", "Kaduna"],
                          "price": [300.0, 280.0], "price_flag": ["observed", "filled_standin"]})
    panel.to_parquet(tmp_path / "panel.parquet")
    x = pd.DataFrame([_live_row(),
                      _live_row(market="Giwa", h=3, inflation_adjusted=np.nan, joint=310.0,
                                note="GRU only: no analyst forecast for this market and origin; no price for 2026-11; forecast from this earlier month")])
    c = jf.client_file(x, tmp_path / "client.csv", str(tmp_path / "panel.parquet"))
    assert list(c.columns) == jf.CLIENT_COLS
    b = c.set_index("market")
    assert b.loc["Biu", "forecast_date"] == "2026-11-15" and b.loc["Biu", "target_month"] == "2026-11"
    assert b.loc["Giwa", "target_month"] == "2027-01" and b.loc["Giwa", "state"] == "Kaduna"
    assert b.loc["Biu", "latest_price_source"] == "FEWS NET"
    assert b.loc["Giwa", "latest_price_source"] == "stand-in (filled_standin)"
    assert not b.loc["Biu", "gru_only"] and b.loc["Giwa", "gru_only"]
    assert not b.loc["Biu", "from_earlier_month"] and b.loc["Giwa", "from_earlier_month"]
    assert b.loc["Giwa", "forecast_ngn_per_kg"] == 310.0


def test_gru_only_when_analyst_missing(monkeypatch, tmp_path):
    # live(): a market with no analyst forecast gets the GRU value, flagged, with ranges from the GRU's own misses
    gru = pd.DataFrame({"market": ["Biu", "Mubi"], "origin": ["2026-10-01"] * 2, "h": [1, 1],
                        "origin_price": [300.0, 300.0], "forecast_price": [330.0, 330.0]})
    gru.to_csv(tmp_path / "gru.csv", index=False)
    an = pd.DataFrame({"market": ["Biu"], "origin": pd.to_datetime(["2026-10-01"]), "h": [1], "p0": [300.0], "recommended": [270.0]})
    joint_misses = pd.DataFrame({"market": ["Biu"] * 30 + ["Mubi"] * 30, "e": np.zeros(60)})
    gru_misses = pd.DataFrame({"market": ["Biu"] * 30 + ["Mubi"] * 30, "e": np.full(60, 0.1)})
    monkeypatch.setattr(jf, "past_misses", lambda *a, **k: joint_misses)
    monkeypatch.setattr(jf, "past_misses_gru", lambda *a, **k: gru_misses)
    x = jf.live(an, str(tmp_path / "gru.csv"), tmp_path / "out.csv").set_index("market")
    assert np.isclose(x.loc["Biu", "joint"], 300 * 1.1 ** 0.25 * 0.9 ** 0.75)
    assert x.loc["Mubi", "joint"] == 330.0 and x.loc["Mubi", "note"].startswith("GRU only")
    assert np.isclose(x.loc["Mubi", "lo80"], 330.0 * np.exp(0.1)) and np.isclose(x.loc["Biu", "lo80"], x.loc["Biu", "joint"])
