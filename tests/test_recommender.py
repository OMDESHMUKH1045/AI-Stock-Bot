"""
Unit tests for the recommendation engine and screener.

All yfinance / network calls are mocked.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.models.recommender import analyse_stock, build_summary_row, rank_stocks
from src.models.screener import StockScreener


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def make_price_df(prices: list[float]) -> pd.DataFrame:
    n = len(prices)
    return pd.DataFrame({
        "Open":   prices,
        "High":   [p * 1.01 for p in prices],
        "Low":    [p * 0.99 for p in prices],
        "Close":  prices,
        "Volume": [1_000_000] * n,
    }, index=pd.date_range(end=pd.Timestamp.now().normalize(), periods=n, freq="D"))


RISING_DF = make_price_df([100 + i for i in range(100)])
FALLING_DF = make_price_df([200 - i for i in range(100)])

STRONG_INFO = {
    "longName": "Strong Corp", "sector": "Tech", "industry": "SW",
    "marketCap": 1_000_000_000, "trailingPE": 12.0, "forwardPE": 10.0,
    "pegRatio": 0.8, "trailingEps": 5.0, "revenueGrowth": 0.30,
    "earningsGrowth": 0.35, "debtToEquity": 20.0, "currentRatio": 3.0,
    "returnOnEquity": 0.35, "returnOnAssets": 0.15,
    "dividendYield": 0.02, "beta": 1.1,
    "fiftyTwoWeekHigh": 200.0, "fiftyTwoWeekLow": 100.0,
    "targetMeanPrice": 180.0, "recommendationMean": 1.8,
}

WEAK_INFO = {
    "longName": "Weak Corp", "sector": "Retail", "industry": "Dept",
    "marketCap": 50_000_000, "trailingPE": 55.0, "forwardPE": 60.0,
    "pegRatio": 4.5, "trailingEps": -2.0, "revenueGrowth": -0.10,
    "earningsGrowth": -0.20, "debtToEquity": 300.0, "currentRatio": 0.5,
    "returnOnEquity": -0.15, "returnOnAssets": -0.05,
    "dividendYield": None, "beta": 2.5,
    "fiftyTwoWeekHigh": 30.0, "fiftyTwoWeekLow": 5.0,
    "targetMeanPrice": 8.0, "recommendationMean": 4.5,
}


def _make_fetcher(history_df: pd.DataFrame, info_dict: dict) -> MagicMock:
    fetcher = MagicMock()
    fetcher.get_history.return_value = history_df
    fetcher.get_info.return_value = info_dict
    return fetcher


# ---------------------------------------------------------------------------
# analyse_stock
# ---------------------------------------------------------------------------

class TestAnalyseStock:
    def test_returns_required_keys(self):
        fetcher = _make_fetcher(RISING_DF, STRONG_INFO)
        with patch("src.models.recommender.compute_sentiment_score",
                   return_value={"score": 60, "signal": "BUY",
                                 "polarity": 0.2, "subjectivity": 0.4,
                                 "headline_count": 3, "headlines": []}):
            result = analyse_stock("AAPL", fetcher, scenario="long_term")
        for key in ("ticker", "scenario", "composite_score", "signal",
                    "technical", "fundamental", "sentiment", "fundamentals_data"):
            assert key in result

    def test_ticker_and_scenario_preserved(self):
        fetcher = _make_fetcher(RISING_DF, STRONG_INFO)
        with patch("src.models.recommender.compute_sentiment_score",
                   return_value={"score": 50, "signal": "HOLD",
                                 "polarity": 0.0, "subjectivity": 0.5,
                                 "headline_count": 0, "headlines": []}):
            result = analyse_stock("MSFT", fetcher, scenario="short_term")
        assert result["ticker"] == "MSFT"
        assert result["scenario"] == "short_term"

    def test_composite_score_in_range(self):
        fetcher = _make_fetcher(RISING_DF, STRONG_INFO)
        with patch("src.models.recommender.compute_sentiment_score",
                   return_value={"score": 55, "signal": "HOLD",
                                 "polarity": 0.05, "subjectivity": 0.4,
                                 "headline_count": 3, "headlines": ["A", "B", "C"]}):
            result = analyse_stock("X", fetcher)
        assert 0 <= result["composite_score"] <= 100

    def test_signal_values(self):
        fetcher = _make_fetcher(RISING_DF, STRONG_INFO)
        with patch("src.models.recommender.compute_sentiment_score",
                   return_value={"score": 70, "signal": "BUY",
                                 "polarity": 0.3, "subjectivity": 0.4,
                                 "headline_count": 5, "headlines": []}):
            result = analyse_stock("Y", fetcher)
        assert result["signal"] in ("BUY", "SELL", "HOLD")

    def test_all_scenarios_run(self):
        import config
        fetcher = _make_fetcher(RISING_DF, STRONG_INFO)
        with patch("src.models.recommender.compute_sentiment_score",
                   return_value={"score": 50, "signal": "HOLD",
                                 "polarity": 0.0, "subjectivity": 0.5,
                                 "headline_count": 3, "headlines": ["A", "B", "C"]}):
            for scenario in config.SCENARIO_WEIGHTS:
                result = analyse_stock("Z", fetcher, scenario=scenario)
                assert 0 <= result["composite_score"] <= 100


# ---------------------------------------------------------------------------
# rank_stocks
# ---------------------------------------------------------------------------

class TestRankStocks:
    def _patched_analyse(self, scores: dict):
        """Return a side_effect function that returns the given score per ticker."""
        def _analyse(ticker, fetcher, scenario="long_term", history_period="1y"):
            return {
                "ticker": ticker,
                "scenario": scenario,
                "composite_score": scores.get(ticker, 50),
                "signal": "HOLD",
                "technical": {}, "fundamental": {}, "sentiment": {},
                "fundamentals_data": {},
            }
        return _analyse

    def test_sorted_by_score_descending(self):
        fetcher = MagicMock()
        scores = {"A": 80, "B": 40, "C": 65}
        with patch("src.models.recommender.analyse_stock",
                   side_effect=self._patched_analyse(scores)):
            results = rank_stocks(["A", "B", "C"], fetcher)
        assert [r["ticker"] for r in results] == ["A", "C", "B"]

    def test_top_n_respected(self):
        fetcher = MagicMock()
        scores = {"A": 80, "B": 70, "C": 60, "D": 50}
        with patch("src.models.recommender.analyse_stock",
                   side_effect=self._patched_analyse(scores)):
            results = rank_stocks(["A", "B", "C", "D"], fetcher, top_n=2)
        assert len(results) == 2
        assert results[0]["ticker"] == "A"


# ---------------------------------------------------------------------------
# build_summary_row
# ---------------------------------------------------------------------------

class TestBuildSummaryRow:
    def test_returns_expected_keys(self):
        result = {
            "ticker": "AAPL",
            "signal": "BUY",
            "composite_score": 75.0,
            "technical": {"score": 80, "latest_price": 150.0, "rsi": 55},
            "fundamental": {"score": 70},
            "sentiment": {"score": 65},
            "fundamentals_data": {"pe_ratio": 22.0, "sector": "Tech"},
        }
        row = build_summary_row(result)
        for key in ("Ticker", "Signal", "Score", "Tech", "Fundamental",
                    "Sentiment", "Price", "RSI", "P/E", "Sector"):
            assert key in row

    def test_ticker_matches(self):
        result = {
            "ticker": "TSLA", "signal": "HOLD", "composite_score": 50,
            "technical": {}, "fundamental": {}, "sentiment": {},
            "fundamentals_data": {},
        }
        assert build_summary_row(result)["Ticker"] == "TSLA"


# ---------------------------------------------------------------------------
# StockScreener
# ---------------------------------------------------------------------------

class TestStockScreener:
    def _make_screener(self, history_df, info_dict):
        fetcher = _make_fetcher(history_df, info_dict)
        return StockScreener(fetcher), fetcher

    def test_no_filters_passes_all(self):
        screener, _ = self._make_screener(RISING_DF, STRONG_INFO)
        result = screener.screen(["AAPL", "MSFT"])
        assert len(result) == 2

    def test_max_pe_filter(self):
        screener, _ = self._make_screener(RISING_DF, STRONG_INFO)
        # STRONG_INFO has pe=12, should pass max_pe=20
        result = screener.screen(["AAPL"], max_pe=20)
        assert len(result) == 1

        screener2, _ = self._make_screener(RISING_DF, WEAK_INFO)
        # WEAK_INFO has pe=55, should NOT pass max_pe=20
        result2 = screener2.screen(["WEAK"], max_pe=20)
        assert len(result2) == 0

    def test_min_revenue_growth_filter(self):
        screener, _ = self._make_screener(RISING_DF, STRONG_INFO)
        result = screener.screen(["X"], min_revenue_growth=0.25)
        assert len(result) == 1  # STRONG has 0.30 growth

        screener2, _ = self._make_screener(RISING_DF, WEAK_INFO)
        result2 = screener2.screen(["Y"], min_revenue_growth=0.10)
        assert len(result2) == 0  # WEAK has -0.10 growth

    def test_empty_history_skips(self):
        fetcher = MagicMock()
        fetcher.get_info.return_value = STRONG_INFO
        fetcher.get_history.return_value = pd.DataFrame()
        screener = StockScreener(fetcher)
        result = screener.screen(["X"])
        assert len(result) == 0
