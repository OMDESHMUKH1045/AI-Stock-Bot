"""
Unit tests for fundamental analysis.

No network calls – all tests use hand-crafted info dicts.
"""

from __future__ import annotations

import math

import pytest

from src.analysis.fundamental import compute_fundamental_score, extract_fundamentals


# ---------------------------------------------------------------------------
# Sample info dicts
# ---------------------------------------------------------------------------

STRONG_INFO = {
    "longName": "Strong Corp",
    "sector": "Technology",
    "industry": "Software",
    "marketCap": 1_000_000_000,
    "trailingPE": 12.0,
    "forwardPE": 10.0,
    "pegRatio": 0.8,
    "trailingEps": 5.0,
    "revenueGrowth": 0.30,
    "earningsGrowth": 0.35,
    "debtToEquity": 20.0,
    "currentRatio": 3.0,
    "returnOnEquity": 0.35,
    "returnOnAssets": 0.15,
    "dividendYield": 0.02,
    "beta": 1.1,
    "fiftyTwoWeekHigh": 200.0,
    "fiftyTwoWeekLow": 100.0,
    "targetMeanPrice": 180.0,
    "recommendationMean": 1.8,
}

WEAK_INFO = {
    "longName": "Weak Corp",
    "sector": "Retail",
    "industry": "Department Stores",
    "marketCap": 50_000_000,
    "trailingPE": 55.0,
    "forwardPE": 60.0,
    "pegRatio": 4.5,
    "trailingEps": -2.0,
    "revenueGrowth": -0.10,
    "earningsGrowth": -0.20,
    "debtToEquity": 300.0,
    "currentRatio": 0.5,
    "returnOnEquity": -0.15,
    "returnOnAssets": -0.05,
    "dividendYield": None,
    "beta": 2.5,
    "fiftyTwoWeekHigh": 30.0,
    "fiftyTwoWeekLow": 5.0,
    "targetMeanPrice": 8.0,
    "recommendationMean": 4.5,
}

SPARSE_INFO: dict = {}


# ---------------------------------------------------------------------------
# extract_fundamentals
# ---------------------------------------------------------------------------

class TestExtractFundamentals:
    def test_all_keys_present(self):
        fd = extract_fundamentals(STRONG_INFO)
        expected = {
            "company_name", "sector", "industry",
            "market_cap", "pe_ratio", "forward_pe", "peg_ratio", "eps",
            "revenue_growth", "earnings_growth",
            "debt_to_equity", "current_ratio",
            "return_on_equity", "return_on_assets",
            "dividend_yield", "beta",
            "52_week_high", "52_week_low",
            "analyst_target", "recommendation_mean",
        }
        assert expected.issubset(fd.keys())

    def test_values_match_info(self):
        fd = extract_fundamentals(STRONG_INFO)
        assert fd["company_name"] == "Strong Corp"
        assert fd["pe_ratio"] == 12.0
        assert fd["revenue_growth"] == 0.30

    def test_sparse_info_returns_nan_defaults(self):
        fd = extract_fundamentals(SPARSE_INFO)
        assert fd["company_name"] == "N/A"
        assert math.isnan(fd["pe_ratio"])

    def test_none_value_becomes_nan(self):
        fd = extract_fundamentals(WEAK_INFO)
        assert math.isnan(fd["dividend_yield"])


# ---------------------------------------------------------------------------
# compute_fundamental_score
# ---------------------------------------------------------------------------

class TestComputeFundamentalScore:
    def test_returns_required_keys(self):
        fd = extract_fundamentals(STRONG_INFO)
        score_dict = compute_fundamental_score(fd)
        for key in ("score", "valuation_signal", "growth_signal",
                    "health_signal", "quality_signal"):
            assert key in score_dict

    def test_score_in_range(self):
        for info in (STRONG_INFO, WEAK_INFO, SPARSE_INFO):
            fd = extract_fundamentals(info)
            s = compute_fundamental_score(fd)
            assert 0 <= s["score"] <= 100

    def test_strong_stock_high_score(self):
        fd = extract_fundamentals(STRONG_INFO)
        s = compute_fundamental_score(fd)
        assert s["score"] >= 60

    def test_weak_stock_low_score(self):
        fd = extract_fundamentals(WEAK_INFO)
        s = compute_fundamental_score(fd)
        assert s["score"] <= 40

    def test_signal_values_valid(self):
        fd = extract_fundamentals(STRONG_INFO)
        s = compute_fundamental_score(fd)
        for key in ("valuation_signal", "growth_signal",
                    "health_signal", "quality_signal"):
            assert s[key] in ("BUY", "SELL", "HOLD")

    def test_strong_signals_bullish(self):
        fd = extract_fundamentals(STRONG_INFO)
        s = compute_fundamental_score(fd)
        assert s["valuation_signal"] == "BUY"
        assert s["growth_signal"] == "BUY"
        assert s["health_signal"] == "BUY"
        assert s["quality_signal"] == "BUY"

    def test_weak_signals_bearish(self):
        fd = extract_fundamentals(WEAK_INFO)
        s = compute_fundamental_score(fd)
        assert s["valuation_signal"] == "SELL"
        assert s["growth_signal"] == "SELL"
        assert s["health_signal"] == "SELL"
        assert s["quality_signal"] == "SELL"
