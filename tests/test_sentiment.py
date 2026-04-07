"""
Unit tests for the sentiment analysis module.

Network calls are patched out so all tests run offline.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from src.analysis.sentiment import compute_sentiment_score, fetch_headlines


# ---------------------------------------------------------------------------
# fetch_headlines
# ---------------------------------------------------------------------------

class TestFetchHeadlines:
    def test_returns_list(self):
        with patch("src.analysis.sentiment._fetch_via_rss", return_value=["Headline A"]):
            result = fetch_headlines("AAPL")
        assert isinstance(result, list)

    def test_uses_rss_by_default(self):
        with patch("src.analysis.sentiment._fetch_via_rss",
                   return_value=["H1", "H2"]) as mock_rss, \
             patch("src.analysis.sentiment.config.NEWS_API_KEY", ""):
            result = fetch_headlines("MSFT")
        mock_rss.assert_called_once()
        assert result == ["H1", "H2"]

    def test_prefers_newsapi_when_key_set(self):
        with patch("src.analysis.sentiment._fetch_via_newsapi",
                   return_value=["NewsAPI headline"]) as mock_api, \
             patch("src.analysis.sentiment.config.NEWS_API_KEY", "fake-key"):
            result = fetch_headlines("TSLA")
        mock_api.assert_called_once()
        assert result[0] == "NewsAPI headline"

    def test_falls_back_to_rss_when_newsapi_empty(self):
        with patch("src.analysis.sentiment._fetch_via_newsapi", return_value=[]), \
             patch("src.analysis.sentiment._fetch_via_rss",
                   return_value=["RSS fallback"]) as mock_rss, \
             patch("src.analysis.sentiment.config.NEWS_API_KEY", "fake-key"):
            result = fetch_headlines("GOOG")
        mock_rss.assert_called_once()
        assert result == ["RSS fallback"]


# ---------------------------------------------------------------------------
# compute_sentiment_score
# ---------------------------------------------------------------------------

POSITIVE_HEADLINES = [
    "Apple reports record quarterly earnings, beats expectations",
    "Strong revenue growth drives AAPL stock higher",
    "Analysts upgrade Apple with positive outlook for next year",
    "Apple launches successful new product, investors celebrate",
]

NEGATIVE_HEADLINES = [
    "Apple faces severe revenue decline amid economic downturn",
    "Stock crashes after disappointing earnings miss",
    "Investors panic as losses mount in tech sector",
    "Analysts downgrade Apple on weak demand concerns",
]

NEUTRAL_HEADLINES = [
    "Apple reports quarterly earnings in line with estimates",
    "Market closed Monday for trading holiday",
]


class TestComputeSentimentScore:
    def _patch_headlines(self, headlines):
        return patch("src.analysis.sentiment.fetch_headlines",
                     return_value=headlines)

    def test_returns_required_keys(self):
        with self._patch_headlines(POSITIVE_HEADLINES):
            result = compute_sentiment_score("AAPL")
        for key in ("score", "signal", "polarity", "subjectivity",
                    "headline_count", "headlines"):
            assert key in result

    def test_score_in_range(self):
        for headlines in (POSITIVE_HEADLINES, NEGATIVE_HEADLINES, NEUTRAL_HEADLINES):
            with self._patch_headlines(headlines):
                result = compute_sentiment_score("X")
            assert 0 <= result["score"] <= 100

    def test_positive_headlines_buy_signal(self):
        with self._patch_headlines(POSITIVE_HEADLINES):
            result = compute_sentiment_score("AAPL")
        assert result["signal"] == "BUY"
        assert result["score"] > 50

    def test_negative_headlines_sell_signal(self):
        with self._patch_headlines(NEGATIVE_HEADLINES):
            result = compute_sentiment_score("AAPL")
        assert result["signal"] == "SELL"
        assert result["score"] < 50

    def test_no_headlines_returns_neutral(self):
        with self._patch_headlines([]):
            result = compute_sentiment_score("AAPL")
        assert result["signal"] == "HOLD"
        assert result["score"] == 50.0
        assert result["headline_count"] == 0

    def test_headline_count_matches(self):
        with self._patch_headlines(POSITIVE_HEADLINES):
            result = compute_sentiment_score("AAPL")
        assert result["headline_count"] == len(POSITIVE_HEADLINES)

    def test_signal_values_valid(self):
        with self._patch_headlines(NEUTRAL_HEADLINES):
            result = compute_sentiment_score("AAPL")
        assert result["signal"] in ("BUY", "SELL", "HOLD")
