from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.backtest.attribution import components, decisions, forward, variants
from src.backtest.engine import signals
from src.backtest.history import archive
from src.backtest.study import study


def prices():
    dates = pd.bdate_range("2023-08-01", "2025-03-31", name="Date")
    p = np.random.default_rng(13).normal(0, .02, len(dates)).cumsum()
    return pd.DataFrame({"Close": 100 * np.exp(p)}, index=dates)


def test_control_and_causality():
    p = prices()
    d = components(p)
    pd.testing.assert_frame_equal(decisions(d.Close, d.full)[["Score", "Signal"]],
                                  signals(p, "technical"))
    pd.testing.assert_frame_equal(components(p.iloc[:100]), d.iloc[:100])


def test_vote_scales():
    d = pd.DataFrame(dict(full=[50], rsi=[-.6], trend=[.6], bb=[0], macd=[0]))
    v = dict(variants(d))
    assert len(v) == 13
    assert v["only_rsi"].iat[0] == 20
    assert v["without_rsi"].iat[0] == 57.5
    assert v["rescaled_without_rsi"].iat[0] == 60


def test_forward_starts_at_next_close_and_excludes_unfinished_returns():
    p = components(prices()).tail(30).copy()
    p["full"] = p.Close.shift(-6) / p.Close.shift(-1) - 1
    p["rsi"] = 0
    records = list(forward(p, 5))
    assert records[0]["Pairs"] == 24
    assert records[0]["Spearman"] == pytest.approx(1)
    assert np.isnan(records[1]["Spearman"])


def test_attribution_export(tmp_path):
    db = tmp_path / "prices.sqlite3"
    archive(db, "DEMO", "synthetic", prices())
    out = tmp_path / "study"
    study(SimpleNamespace(db=db, ids=None, demo=False, start="2024-01-01", end="2024-12-31",
                          holdout_end="2025-03-31", export=out, indicators=True))
    r = pd.read_csv(out / "results.csv")
    assert len(r) == 39
    assert r.loc[r.Variant == "full", "DeltaPP"].eq(0).all()
    assert len(pd.read_csv(out / "correlations.csv")) == 30
