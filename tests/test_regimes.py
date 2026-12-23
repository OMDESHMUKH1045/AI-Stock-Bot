from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.backtest.attribution import components, variants
from src.backtest.engine import signals
from src.backtest.history import archive
from src.backtest.regimes import (POLICIES, classify, periods, policies, run_regimes,
                                  walk_forward)


def sample():
    dates = pd.bdate_range("2021-07-01", "2024-06-28", name="Date")
    x = np.random.default_rng(17).normal(.0002, .018, len(dates))
    return pd.DataFrame({"Close": 100 * np.exp(x.cumsum())}, index=dates)


def test_states_and_priority():
    price = pd.Series(np.exp(np.arange(85) / 100))
    assert classify(price).iloc[:63].eq("warmup").all()
    assert classify(price).iloc[-1] == "bull"
    assert classify(1 / price).iloc[-1] == "bear"
    assert classify(price * 0 + 1).iloc[-1] == "range"
    price.iloc[-1] *= 2
    assert classify(price).iloc[-1] == "stress"


def test_regime_equivalence_and_causality():
    data = sample().iloc[:300]
    state, panel = policies(data)
    prefix, short = policies(data.iloc[:180])
    pd.testing.assert_series_equal(state.iloc[:180], prefix)
    for policy in POLICIES:
        pd.testing.assert_frame_equal(panel[policy].iloc[:180], short[policy])
    production = signals(data, "technical")
    pd.testing.assert_frame_equal(panel["full"].iloc[63:, 1:], production.iloc[63:])
    reduced = dict(variants(components(data)))["rescaled_without_trend"]
    np.testing.assert_allclose(panel["no_trend"].Score.iloc[63:], reduced.iloc[63:])
    assert panel["regime"].Signal[state == "bull"].eq("BUY").all()
    assert panel["regime"].Signal[state.isin(["stress", "bear"])].eq("SELL").all()
    mask = state == "range"
    pd.testing.assert_frame_equal(panel["regime"][mask], panel["no_trend"][mask])


def test_walk_forward_never_trains_on_target():
    rows = [dict(Start=f"{y}-01-01", Window="year", Policy=k,
                 **{"Net return %": float(k == "regime")})
            for y in range(2021, 2025) for k in POLICIES]
    data = pd.DataFrame(rows)
    data.loc[data.Start.eq("2023-01-01") & data.Policy.eq("hold"), "Net return %"] = 1000
    folds = walk_forward(data)
    assert folds.Selected.tolist() == ["regime", "hold"]
    assert folds.TrainThrough.tolist() == [2022, 2023]
    assert folds.Realized.tolist() == [1., 0.]


def test_periods_reject_short_training():
    with pytest.raises(ValueError, match="two full"):
        list(periods("2022-01-01", "2023-12-31"))


def test_regime_export(tmp_path):
    db = tmp_path / "db"
    out = tmp_path / "out"
    archive(db, "ONE", "mock", sample())
    args = SimpleNamespace(db=db, export=out, demo=False, start="2022-01-01", end="2024-06-28")
    run_regimes(args)
    results = pd.read_csv(out / "results.csv")
    assert len(results) == 30
    hold = results[results.Policy == "hold"]
    np.testing.assert_allclose(hold.TimingPP, 0, atol=1e-9)
    assert not hold.Outperformed.any()
    assert len(pd.read_csv(out / "walk_forward.csv")) == 1
    trades = pd.read_csv(out / "trades.csv")
    assert (trades.EntrySignal < trades.Entry).all()
    with pytest.raises(ValueError, match="new export"):
        run_regimes(args)
    assert (out / "report.html").read_text().count("__DATA__") == 0
    assert pd.read_csv(out / "sensitivity.csv").empty
    risk = pd.read_csv(out / "risk.csv").set_index("Policy")
    assert risk.at["passive_40", "ReturnPct"] == pytest.approx(.4 * risk.at["hold", "ReturnPct"])


def test_exclusions_and_missing_sectors(tmp_path):
    from src.backtest.robustness import exclusions
    rows = [{"Window": "baseline", "Symbol": name, "Policy": "full", "Net return %": ret}
            for name, ret in zip(["AA", "BB", "CC"], [1., 3., 9.])]
    groups = tmp_path / "sectors.csv"
    groups.write_text("Symbol,Sector\nAA,X\nBB,X\nCC,Y\n")
    ex = exclusions(pd.DataFrame(rows), groups)
    assert ex[ex.Level == "Sector"].full.tolist() == [9., 2.]
    groups.write_text("Symbol,Sector\nAA,X\n")
    with pytest.raises(ValueError, match="needs a sector"):
        exclusions(pd.DataFrame(rows), groups)
