"""Offline multi-symbol robustness checks."""
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.backtest.history import archive
from src.backtest.study import evaluate, study, windows


def fixture():
    idx = pd.bdate_range("2023-10-02", "2025-03-31", name="Date")
    close = 100 + np.arange(len(idx)) * .2
    return pd.DataFrame({"Close": close, "Score": 65., "Signal": "BUY"}, index=idx)


def test_windows_and_chronology():
    w = list(windows("2021-01-01", "2025-12-31", "2026-12-18"))
    assert len(w) == 21
    assert sum(k == "year" for k, *_ in w) == 5
    assert sum(k == "offset" for k, *_ in w) == 12
    assert w[-1][1] > w[0][2]
    with pytest.raises(ValueError):
        list(windows("2023-02-01", "2024-12-31"))


def test_basket_and_gap():
    a = fixture()
    b = a.drop(pd.Timestamp("2024-04-10")).copy()
    b["Signal"] = "HOLD"
    results, trades, basket = evaluate({"A": a, "B": b}, list(windows("2024-01-01", "2024-12-31")))
    assert len(results) == 8
    assert len(trades) == 1
    assert pd.Timestamp("2024-04-10") not in basket.index
    base = results[results.Window == "baseline"]
    assert basket.Equity.iloc[-1] == pytest.approx(base["Final equity"].mean())
    assert base.iloc[0]["Excess (pp)"] == pytest.approx(0)
    assert base.iloc[1]["Round trips"] == 0
    assert results.loc[results.Symbol == "A"].iloc[1]["Trading costs"] == 0


def test_fail_on_inadequate_history():
    w = list(windows("2024-01-01", "2024-12-31"))
    with pytest.raises(ValueError, match="coverage"):
        evaluate({"short": fixture().loc["2024-02-01":]}, w)


def test_archive_study(tmp_path):
    db = tmp_path / "archive.sqlite3"
    data = fixture()[["Close"]]
    key = archive(db, "ABC", "synthetic", data)
    archive(db, "ABC", "other", data)
    args = SimpleNamespace(db=db, export=tmp_path / "output", start=date(2024, 1, 1),
                           end=date(2024, 12, 31), holdout_end=date(2025, 3, 31), ids=None, demo=False)
    with pytest.raises(ValueError, match="exactly one"):
        study(args)
    args.ids = [key]
    study(args)
    assert len(pd.read_csv(args.export / "results.csv")) == 5
    assert set(pd.read_csv(args.export / "basket.csv").Window) == {"baseline", "holdout"}
    with pytest.raises(ValueError, match="new export"):
        study(args)
