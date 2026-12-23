from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.backtest.history import archive
from src.backtest.sizing import METHODS, RULES, account, run_sizing, select, targets


def test_lagged_tiers_and_volatility():
    scores = np.array([55, 60, 65, 50, 39, 80.])
    vol = np.array([.30, .31, .15, .60, .01, 0])
    fills = np.array([0, 1, 0, 0, 0, -1])
    expected = {
        "full": [np.nan, 1, np.nan, np.nan, np.nan, 0],
        "entry_volatility": [np.nan, .5, np.nan, np.nan, np.nan, 0],
        "entry_score": [np.nan, .5, np.nan, np.nan, np.nan, 0],
        "half": [np.nan, .5, np.nan, np.nan, np.nan, 0],
        "score": [np.nan, .5, .75, 1, .25, 0],
        "volatility": [np.nan, .5, np.nan, 1, .25, 0],
        "capped_score": [np.nan, .5, np.nan, 1, .25, 0],
    }
    for method in METHODS:
        np.testing.assert_allclose(targets(scores, vol, fills, method), expected[method])
    vol[0] = 0
    assert targets(scores, vol, fills, "volatility")[1] == 1
    assert targets(scores, vol, fills, "capped_score")[1] == .5


def test_exact_post_fee_weights_cash_and_liquidation():
    prices = np.array([75., 100., 120., 80., 90., 110.])
    instructions = np.array([np.nan, .5, .75, .25, 1., 0.])
    equity, weight, trades, fees = account(prices, instructions, 25)
    np.testing.assert_allclose(weight[1:], instructions[1:], atol=1e-12)
    np.testing.assert_allclose(fees, abs(trades) * .0025)
    cash = 10000 - (trades + fees).cumsum()
    shares = (trades / prices).cumsum()
    assert cash.min() > -1e-8 and shares.min() > -1e-8
    np.testing.assert_allclose(cash + shares * prices, equity)
    assert cash[-1] == pytest.approx(equity[-1])


def test_cash_sleeve_drifts_without_trades():
    price = np.array([89., 100., 200., 220.])
    equity, weights, trades, fees = account(price, np.array([np.nan, .5, np.nan, 0]), 0)
    np.testing.assert_allclose(equity, [10000, 10000, 15000, 16000])
    assert weights[2] == pytest.approx(2/3)
    assert trades[2] == fees.sum() == 0
    with pytest.raises(ValueError):
        account(price, np.array([np.nan, 1.2, np.nan, 0]), 10)
    with pytest.raises(ValueError):
        account(price, np.array([np.nan, 1., np.nan, np.nan]), 10)


def test_walk_forward_ignores_current_year_and_comparison_group():
    rows = []
    for group in ("train", "check"):
        for year in (2021, 2022, 2023):
            for rule in RULES:
                for method in METHODS:
                    good = method == ("score" if group == "check" or year == 2023 else "half")
                    for i, price in enumerate([10000, 10100, 10300 if good else 9850]):
                        rows.append(dict(Dataset=group, Rule=rule.name, Window="year", Method=method,
                                         Date=pd.Timestamp(year, 1, i+1), Equity=price))
    assert select(pd.DataFrame(rows)).Selected.tolist() == ["half", "half"]


def test_sizing_cli_export(tmp_path):
    dates = pd.bdate_range("2020-07-27", "2023-03-31", name="Date")
    rng = np.random.default_rng(75)
    data = pd.DataFrame({"Close": 80 * np.exp(rng.normal(0, .02, len(dates)).cumsum())}, index=dates)
    args = SimpleNamespace(db=tmp_path / "a", check_db=tmp_path / "b", start="2021-01-01",
                           end="2023-03-31", export=tmp_path / "out", demo=False)
    archive(args.db, "AAA", "synthetic", data)
    archive(args.check_db, "BBB", "synthetic", data * 2)
    run_sizing(args)
    summary = pd.read_csv(args.export / "summary.csv")
    assert len(summary) == 168
    assert len(pd.read_csv(args.export / "walk_forward.csv")) == 4
    ledger = pd.read_csv(args.export / "orders.csv")
    assert (ledger.Decision < ledger.Fill).all()
    assert ledger.Target.between(0, 1).all()
    assert summary[summary.Method == "full"].BeatFull.eq(0).all()


def test_entry_only_methods_size_again_after_reentry():
    scores = np.array([66., 55., 35., 60., 59., 55.])
    vol = np.array([.1, .5, .2, .6, .2, .4])
    fills = np.array([0, 1, 0, -1, 1, -1])
    np.testing.assert_allclose(targets(scores, vol, fills, "entry_score"), [np.nan, 1., np.nan, 0, .75, 0])
    np.testing.assert_allclose(targets(scores, vol, fills, "entry_volatility"), [np.nan, 1., np.nan, 0, .25, 0])
