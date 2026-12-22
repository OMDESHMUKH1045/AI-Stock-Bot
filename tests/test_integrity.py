"""Regression cases from the first scoring review. No provider calls."""
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from src.analysis.fundamental import compute_fundamental_score as fundamental
from src.analysis.sentiment import score_headlines
from src.analysis.technical import compute_technical_score
from src.data.demo import DemoFetcher
from src.data.fetcher import StockDataFetcher
from src.models.recommender import analyse_stock, rank_stocks
from src.models.screener import StockScreener


@pytest.fixture
def feed():
    return DemoFetcher(["DEMO1"])


def test_valuation_is_continuous():
    a, b = [fundamental({"pe_ratio": pe})["score"] for pe in (14.99, 15)]
    assert 0 <= a - b < 0.1


@pytest.mark.parametrize("info", [{"trailingPE": 12}, {"debtToEquity": -100},
                                  {"trailingPE": "N/A", "pegRatio": float("inf")}])
def test_sparse_fundamentals_block_scores(feed, info):
    feed.get_info = lambda _: info
    r = analyse_stock("DEMO1", feed)
    assert r["signal"] == "INCOMPLETE" and "fundamentals" in r["missing"]
    assert rank_stocks(["DEMO1"], feed) == []


def test_negative_equity_blocks_even_rich_data(feed):
    info = dict(feed.get_info("DEMO1"), debtToEquity=-100)
    feed.get_info = lambda _: info
    assert analyse_stock("DEMO1", feed)["composite_score"] is None
    assert not StockScreener(feed).screen(["DEMO1"], max_debt_to_equity=50)


@pytest.mark.parametrize("pe", [-9, 0, None, "bad"])
def test_invalid_multiple(feed, pe):
    feed.get_info = lambda _: {"trailingPE": pe}
    assert not StockScreener(feed).screen(["DEMO1"], max_pe=20)


def test_blank_duplicate_news(feed):
    news = [" ", None, "[Removed]", "Great results!", " GREAT  results ", "<b>Great results</b>"]
    assert score_headlines(news, "DEMO1")["headline_count"] == 1
    feed.headlines = lambda _: news
    assert analyse_stock("DEMO1", feed)["missing"] == ["headlines"]


def test_one_headline_cannot_drive_a_trade(feed):
    for title in ["Company reports excellent growth", "Company reports a terrible loss"]:
        feed.headlines = lambda _: [title]
        assert analyse_stock("DEMO1", feed, "short_term")["signal"] == "INCOMPLETE"


@pytest.mark.parametrize("age", [8, -2])
def test_bad_dates_block_live_scores_and_screening(feed, age):
    frame = feed.get_history("DEMO1")
    frame.index = pd.date_range(end=pd.Timestamp.now().normalize()-pd.Timedelta(days=age),
                                periods=len(frame))
    feed.offline = False
    feed.get_history = lambda *a, **k: frame
    with patch("src.models.recommender.compute_sentiment_score", return_value={}):
        with pytest.raises(ValueError, match="date"):
            analyse_stock("DEMO1", feed)
    assert not StockScreener(feed).screen(["DEMO1"])
    assert feed.get_current_price("DEMO1") is None


@pytest.mark.parametrize("problem", ["duplicate", "reverse", "gap", "invalid"])
def test_malformed_series(feed, problem):
    df = feed.get_history("DEMO1")
    if problem == "duplicate":
        df = pd.concat([df, df.tail(1)])
    elif problem == "reverse":
        df = df.iloc[::-1]
    elif problem == "gap":
        df = df.drop(df.index[-30:-5])
    else:
        df.iloc[-4, 0] = -1
    feed.get_history = lambda *a, **k: df
    with pytest.raises(ValueError):
        analyse_stock("DEMO1", feed)


def test_component_accounting(feed):
    report = analyse_stock("DEMO1", feed)
    assert round(sum(report["contributions"].values()), 2) == report["composite_score"]
    assert report["fundamental"]["coverage"] == 8
    assert report["sentiment"]["headline_count"] >= 3


def test_price_scaling(feed):
    df = feed.get_history("DEMO1")
    assert compute_technical_score(df)["score"] == compute_technical_score(df * 100)["score"]


def test_refresh_cache():
    feed = StockDataFetcher(["ABC"])
    provider = Mock()
    provider.history.return_value = pd.DataFrame({"Close": [1.]}, index=[pd.Timestamp.now()])
    with patch("src.data.fetcher.yf.Ticker", return_value=provider), patch(
            "src.data.fetcher.monotonic", side_effect=[0, 30, 301]):
        for _ in range(3):
            feed.get_history("ABC")
    assert provider.history.call_count == 2


def test_publication_dates():
    from datetime import datetime, timezone
    from src.analysis.sentiment import recent_publication
    now = datetime(2026, 1, 8, 12, tzinfo=timezone.utc)
    assert recent_publication("Thu, 08 Jan 2026 10:00:00 GMT", now)
    assert recent_publication("2026-01-01T12:00:00Z", now)
    for stamp in (None, "bad", "2026-01-01T11:59:59Z", "2026-01-09T12:00:00Z",
                  "2026-01-08T11:00:00"):
        assert not recent_publication(stamp, now)


def test_trend_efficiency():
    for prices in [range(1, 101), range(100, 0, -1)]:
        r = compute_technical_score(pd.DataFrame({"Close": prices}))
        assert r["efficiency"] == 1
        assert r["components"]["rsi"] == r["components"]["bb"] == 0


def test_legacy_preset_matches_daily(feed):
    old = analyse_stock("DEMO1", feed, "day_trading")
    new = analyse_stock("DEMO1", feed, "trend_daily")
    for key in ("scenario", "signal", "composite_score", "contributions"):
        assert old[key] == new[key]


def test_live_news_adapters():
    from datetime import datetime, timezone
    from email.utils import format_datetime
    import json
    from src.analysis.sentiment import _fetch_via_newsapi, _fetch_via_rss
    now = datetime.now(timezone.utc)
    with patch("src.analysis.sentiment.urllib.request.urlopen") as call:
        read = call.return_value.__enter__.return_value.read
        read.return_value = json.dumps({"articles": [
            {"title": "Fresh", "publishedAt": now.isoformat()},
            {"title": "Undated"}, {"title": "Old", "publishedAt": "2000-01-01T00:00:00Z"}]})
        assert _fetch_via_newsapi("TEST", 10) == ["Fresh"]
        read.return_value = (f"<rss><channel><item><title>Fresh</title><pubDate>{format_datetime(now)}</pubDate>"
                             "</item><item><title>Undated</title></item></channel></rss>").encode()
        assert _fetch_via_rss("TEST", 10) == ["Fresh"]
