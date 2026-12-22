"""Offline acceptance checks for the public demo and incomplete inputs."""
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.analysis.technical import compute_technical_score
from src.data.demo import DemoFetcher, SYMBOLS
from src.models.portfolio import Portfolio, parse_holdings
from src.models.recommender import analyse_stock, rank_stocks
from src.models.screener import StockScreener


@pytest.fixture
def feed():
    return DemoFetcher(list(SYMBOLS))


def test_offline_ranking(feed):
    with patch("src.data.fetcher.yf.Ticker", side_effect=AssertionError), \
         patch("src.analysis.sentiment.fetch_headlines", side_effect=AssertionError):
        results = rank_stocks([*SYMBOLS, "UNKNOWN"], feed)
    assert [r["ticker"] for r in results] == list(SYMBOLS)
    assert results[0]["as_of"] == "2025-12-31"


def test_no_price_no_signal(feed):
    with pytest.raises(ValueError):
        analyse_stock("UNKNOWN", feed)


def test_no_news_or_fundamentals(feed):
    feed.get_info = lambda _: {}
    feed.headlines = lambda _: []
    result = analyse_stock("DEMO1", feed)
    assert result["signal"] == "INCOMPLETE"
    assert result["composite_score"] is None
    assert rank_stocks(["DEMO1"], feed) == []


def test_screener_requires_evidence(feed):
    feed.get_info = lambda _: {}
    assert StockScreener(feed).screen(["DEMO1"], max_pe=20) == []
    feed.get_history = lambda *a, **k: pd.DataFrame({"Close": [8., 9.]})
    assert StockScreener(feed).screen(["DEMO1"], require_sma_bullish=True) == []


def test_flat_price_and_irrelevant_gaps():
    frame = pd.DataFrame({"Close": [12.] * 100, "Volume": [float("nan")] * 100})
    result = compute_technical_score(frame)
    assert result["rsi"] == result["score"] == 50
    frame.loc[99, "Close"] = float("nan")
    assert pd.isna(compute_technical_score(frame)["latest_price"])


@pytest.mark.parametrize("inputs", [["X:nan"], ["X:inf"], ["X:-1"], ["X:0"], [":1"],
                                    ["X:1", "x:2"], ["X"], []])
def test_invalid_holdings(inputs):
    with pytest.raises(ValueError):
        parse_holdings(inputs)


def test_portfolio(feed):
    port = Portfolio({"DEMO1": 2, "DEMO2": 3})
    assert sum(r["Weight %"] for r in port.snapshot(feed)) == pytest.approx(100)
    feed.get_info = lambda t: {"currency": "USD" if t == "DEMO1" else "INR"}
    assert all(r["Weight %"] is None for r in port.snapshot(feed))
    rows = Portfolio({"DEMO1": 2, "UNKNOWN": 3}).snapshot(feed)
    assert rows[-1]["Value"] is None and rows[0]["Weight %"] is None


def test_dashboard():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "streamlit_app.py"), default_timeout=25).run()
    assert not app.exception
    app.button(key="search_analyse").click().run()
    assert not app.exception and len(app.metric) == 5
    for key in ("search_compare", "run_market_analysis", "run_main_screener", "calculate_portfolio"):
        app.button(key=key).click().run()
        assert not app.exception and len(app.dataframe) > 0
    app.toggle(key="demo").set_value(False).run()
    assert not app.exception and len(app.metric) == 0
