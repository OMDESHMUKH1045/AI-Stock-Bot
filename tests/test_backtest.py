from datetime import date
from io import StringIO
from pathlib import Path
import json

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.backtest.engine import run, signals, simulate
from src.backtest.history import archive, catalog, load, normalize, read_csv
from src.data.demo import DemoFetcher
from src.models.recommender import analyse_stock


@pytest.fixture
def prices():
    return DemoFetcher([]).get_history("DEMO1")


def series(prices, actions):
    return pd.DataFrame({"Close": prices, "Score": 50., "Signal": actions.split()},
                        index=pd.date_range("2024-01-01", periods=len(prices)))


def test_delayed_fills_and_costs():
    r = simulate(series([1, 100, 120, 110, 130], "BUY HOLD SELL HOLD HOLD"), 1000, 50, 50)
    expected = 1000 * 110 / 100 * .99 / 1.01
    assert r.curve.Fill.tolist() == ["", "BUY", "", "SELL", ""]
    assert r.metrics["Final equity"] == pytest.approx(expected)
    assert r.trades.NetPnL.sum() == pytest.approx(expected - 1000)
    assert r.curve.BuyHold.iloc[-1] == pytest.approx(1000 * 130 / 100 * .99 / 1.01)
    assert r.metrics["Trading costs"] == pytest.approx(1000 / 1.01 * .021)


def test_final_close_and_drawdown():
    r = simulate(series([5, 10, 8, 12], "BUY BUY INCOMPLETE HOLD"), 1000, 0, 0)
    assert r.metrics["Max drawdown %"] == pytest.approx(-20)
    assert r.metrics["Final equity"] == 1200
    assert r.trades.Reason.tolist() == ["END"]
    assert r.metrics["Incomplete sessions"] == 1


def test_no_last_session_entry():
    r = simulate(series([5, 10, 8], "HOLD BUY BUY"), 1000, 1, 2)
    assert r.trades.empty and r.metrics["Sharpe"] is None
    assert r.metrics["Net return %"] == 0 and r.metrics["Win rate %"] is None


@pytest.mark.parametrize("args", [(0,0,0), (100,-1,0), (100,0,float("nan")), (100,6000,5000)])
def test_invalid_parameters(args):
    with pytest.raises(ValueError):
        simulate(series([2,3,4], "BUY HOLD SELL"), *args)


def test_future_changes_do_not_change_past(prices):
    before = run(prices).curve
    prices.iloc[180:, 0] *= 2
    after = run(prices).curve
    cut = prices.index[180]
    pd.testing.assert_frame_equal(before.loc[before.index < cut], after.loc[after.index < cut])
    assert before.loc[cut, "Close"] != after.loc[cut, "Close"]


def test_replay_warmup(prices):
    r = run(prices, start=prices.index[100].date(), end=prices.index[160].date())
    assert len(r.curve) == 61
    assert r.curve.Shares.iloc[0] == 0
    assert r.curve.Score.iloc[0] == signals(prices, "technical").Score.iloc[100]


def test_snapshot_is_immutable(tmp_path, prices):
    db = tmp_path / "data.sqlite3"
    key = archive(db, "demo1", "test", prices)
    assert archive(db, "DEMO1", "test", prices) == key
    prices.iloc[-1, 0] *= 2
    assert archive(db, "demo1", "test", prices) != key
    assert len(catalog(db)) == 2
    assert load(db, key).Close.iloc[-1] == prices.Close.iloc[-1] / 2
    with pytest.raises(ValueError):
        load(db, "missing")


def evidence(prices):
    f = DemoFetcher([])
    return prices.assign(AvailableOn=(prices.index-pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                         Info=json.dumps(f.get_info("DEMO1")), Headlines=json.dumps(f.headlines("DEMO1")))


def test_composite_replays_archived_inputs(tmp_path, prices):
    df = read_csv(StringIO(evidence(prices).to_csv(index_label="Date")))
    db = tmp_path / "data.db"
    saved = load(db, archive(db, "demo1", "test", df))
    r = run(saved, mode="long_term")
    live = analyse_stock("DEMO1", DemoFetcher([]))
    assert r.curve.Score.iloc[-1] == live["composite_score"]
    assert r.curve.Signal.iloc[-1] == live["signal"]
    saved.loc[saved.index[-1], "Headlines"] = "[]"
    assert run(saved, "long_term").curve.Signal.iloc[-1] == "INCOMPLETE"


@pytest.mark.parametrize("offset", [0, 1, -8])
def test_reject_invalid_evidence_dates(prices, offset):
    df = evidence(prices)
    df["AvailableOn"] = (df.index+pd.Timedelta(days=offset)).strftime("%Y-%m-%d")
    with pytest.raises(ValueError, match="Evidence"):
        normalize(df)


def test_no_live_fallback(prices):
    with pytest.raises(ValueError, match="dated"):
        run(prices, "long_term")
    with pytest.raises(ValueError):
        run(prices.iloc[:40])
    with pytest.raises(ValueError):
        read_csv(StringIO("Date,Close\n2020-01-01,0"))


def test_backtest_tab():
    path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = AppTest.from_file(str(path), default_timeout=30).run()
    app.button(key="run_backtest").click().run()
    assert not app.exception and len(app.metric) == 3
    assert len(app.dataframe) == 2


def test_independent_equity_calculation(prices):
    r = run(prices)
    d = r.curve
    target = d.Signal.map({"BUY": 1., "SELL": 0.}).ffill().shift().fillna(0)
    target.iloc[-1] = 0
    change = target.diff().fillna(0)
    factors = 1 + d.Close.pct_change().fillna(0) * target.shift().fillna(0)
    factors[change > 0] /= 1.001
    factors[change < 0] *= .999
    assert d.Equity.tolist() == pytest.approx((10000 * factors.cumprod()).tolist())
    assert r.trades.NetPnL.sum() == pytest.approx(d.Equity.iloc[-1] - 10000)


def test_cli_snapshot_and_export(tmp_path, capsys):
    from main import build_parser
    parser = build_parser()
    db = str(tmp_path / "history.sqlite3")
    args = parser.parse_args(["--demo", "history", "--ticker", "DEMO1", "--db", db])
    args.func(args)
    key = catalog(db).iloc[0].id
    export = tmp_path / "run"
    args = parser.parse_args(["backtest", "--dataset", key, "--db", db, "--export", str(export)])
    args.func(args)
    assert set(p.name for p in export.iterdir()) == {"daily.csv", "summary.csv", "trades.csv"}
    assert "Net return" in capsys.readouterr().out
    with pytest.raises(ValueError):
        args.func(args)
