from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import simulate
from src.backtest.history import archive
from src.backtest.timing import RULES, Rule, events, orders, replay, run_timing, select


def test_control_matches_engine_each_day():
    rng = np.random.default_rng(4)
    p = 100 * np.exp(rng.normal(0, .01, 150).cumsum())
    scores = rng.integers(30, 71, len(p))
    frame = pd.DataFrame(dict(Close=p, Score=scores), index=pd.bdate_range("2021-01-01", periods=len(p)))
    for rule in RULES:
        side = orders(scores, rule)
        assert side[-1] != 1 and side.sum() == 0
        assert set(side.cumsum()) <= {0, 1}
        if rule.delay or rule.confirm:
            continue
        frame["Signal"] = np.select([scores >= rule.buy, scores <= rule.sell], ["BUY", "SELL"], "HOLD")
        for cost in (0, 10, 25):
            equity, stats = replay(p, side, cost)
            reference = simulate(frame, 10000, cost / 2, cost / 2)
            np.testing.assert_allclose(equity, reference.curve.Equity, rtol=1e-10)
            assert stats["Trades"] == len(reference.trades)
            assert stats["ExposurePct"] == pytest.approx(reference.metrics["Exposure %"])


def test_delay_ignores_reversals_and_exits_only_once():
    scores = np.array([60, 40, 65, 35, 65, 50, 62, 50, 50, 50])
    fills = orders(scores, Rule("delay5", delay=5))
    assert fills.tolist() == [0, 1, 0, 0, 0, 0, 0, -1, 0, 0]
    assert orders(scores[:5], Rule("delay20", delay=20)).tolist() == [0, 1, 0, 0, -1]


def test_confirmation_and_final_close():
    scores = np.array([60, 45, 61, 60, 40, 40, 60, 60])
    assert orders(scores, Rule("confirm", confirm="buy")).tolist() == [0, 0, 0, 0, 1, -1, 0, 0]
    assert orders(scores, Rule("confirm", confirm="sell")).tolist() == [0, 1, 0, 0, 0, 0, -1, 0]
    assert not orders(np.array([50, 60, 60]), RULES[0]).any()


def test_outcomes_use_fills_and_ignore_terminal_sales():
    data = pd.DataFrame({"Close": np.arange(1, 10)}, index=pd.bdate_range("2021-01-01", periods=9))
    rows = list(events(data, np.array([0, 1, 0, -1, 1, 0, 0, 0, -1])))
    assert [r["Side"] for r in rows] == ["buy", "sell", "buy"]
    assert rows[1]["Forward5Pct"] == pytest.approx(125)
    assert np.isnan(rows[2]["Forward5Pct"])


def test_future_and_check_cannot_select_policy():
    rows = [dict(Dataset=group, Symbol=group, Window="year", Year=y, Rule=rule.name, HoldPct=5,
                 NetPct=(1000 if rule.name == "delay5" and (group == "check" or y == 2023) else 1))
            for group in ("train", "check") for y in range(2021, 2025) for rule in RULES]
    folds = select(pd.DataFrame(rows))
    assert folds[folds.Year == 2023].Selected.eq("control").all()
    assert folds[folds.Year == 2024].Selected.eq("delay5").all()


def test_archive_timing(tmp_path):
    args = SimpleNamespace(db=tmp_path / "a", check_db=tmp_path / "b", export=tmp_path / "timing",
                           start="2021-01-01", end="2023-06-30", demo=False)
    idx = pd.bdate_range("2020-07-27", "2023-06-30")
    frame = pd.DataFrame({"Close": 100 + np.sin(np.arange(len(idx)) / 10)}, index=idx)
    archive(args.db, "ONE", "synthetic", frame)
    archive(args.check_db, "TWO", "synthetic", frame)
    run_timing(args)
    assert len(pd.read_csv(args.export / "results.csv")) == 2 * 13 * 6
    assert len(pd.read_csv(args.export / "walk_forward.csv")) == 2
    args.export = tmp_path / "second"
    args.check_db = args.db
    with pytest.raises(ValueError, match="distinct"):
        run_timing(args)


def test_rotations_match_direct_products():
    from src.backtest.timing import rotation_check
    for n in (9, 10):
        close = np.array([90., 100., 102., 96., 98., 120., 109., 101., 95., 110.])[:n]
        fills = np.array([0, 1, 0, -1, 0, 1, -1, 0, 0, 0])[:n]
        mask = fills.cumsum()[1:-1]
        ratio = close[2:] / close[1:-1]
        values = [(ratio[np.roll(mask, i) == 1].prod() * (.999 / 1.001)**2 - 1) * 100
                  for i in range(n - 2)]
        stats = rotation_check(close, fills, 10)
        assert stats["ShiftMedianPct"] == pytest.approx(np.median(values[1:]))
        assert stats["AboveShiftPP"] == pytest.approx(values[0] - np.median(values[1:]))
        assert rotation_check(close, fills * 0, 10)["ShiftRankPct"] == 50
