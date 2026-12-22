"""
Unit tests for technical analysis indicators and scoring.

These tests use synthetic price data so they work fully offline
without any network calls.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.technical import (
    add_all_indicators,
    add_bollinger_bands,
    add_ema,
    add_macd,
    add_rsi,
    add_sma,
    compute_technical_score,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_price_df(prices: list[float]) -> pd.DataFrame:
    """Build a minimal OHLCV DataFrame from a list of closing prices."""
    n = len(prices)
    return pd.DataFrame({
        "Open":   prices,
        "High":   [p * 1.01 for p in prices],
        "Low":    [p * 0.99 for p in prices],
        "Close":  prices,
        "Volume": [1_000_000] * n,
    }, index=pd.date_range("2024-01-01", periods=n, freq="D"))


# 100 days of steadily rising prices
RISING = make_price_df([100 + i for i in range(100)])
# 100 days of falling prices
FALLING = make_price_df([200 - i for i in range(100)])
# Flat price series
FLAT = make_price_df([150.0] * 100)


# ---------------------------------------------------------------------------
# SMA
# ---------------------------------------------------------------------------

class TestSMA:
    def test_column_created(self):
        df = add_sma(RISING, window=10)
        assert "SMA_10" in df.columns

    def test_correct_value(self):
        df = add_sma(RISING, window=5)
        expected = RISING["Close"].iloc[:5].mean()
        assert pytest.approx(df["SMA_5"].iloc[4], rel=1e-6) == expected

    def test_nan_for_insufficient_data(self):
        df = add_sma(RISING, window=10)
        assert df["SMA_10"].iloc[0:9].isna().all()

    def test_does_not_mutate_input(self):
        original = RISING.copy()
        add_sma(RISING, window=10)
        pd.testing.assert_frame_equal(RISING, original)


# ---------------------------------------------------------------------------
# EMA
# ---------------------------------------------------------------------------

class TestEMA:
    def test_column_created(self):
        df = add_ema(RISING, window=12)
        assert "EMA_12" in df.columns

    def test_last_value_is_finite(self):
        df = add_ema(RISING, window=12)
        assert np.isfinite(df["EMA_12"].iloc[-1])


# ---------------------------------------------------------------------------
# RSI
# ---------------------------------------------------------------------------

class TestRSI:
    def test_column_created(self):
        df = add_rsi(RISING)
        assert "RSI" in df.columns

    def test_rsi_range(self):
        df = add_rsi(RISING).dropna()
        assert (df["RSI"] >= 0).all() and (df["RSI"] <= 100).all()

    def test_rising_prices_high_rsi(self):
        df = add_rsi(RISING).dropna()
        assert df["RSI"].iloc[-1] > 60

    def test_falling_prices_low_rsi(self):
        df = add_rsi(FALLING).dropna()
        assert df["RSI"].iloc[-1] < 40


# ---------------------------------------------------------------------------
# MACD
# ---------------------------------------------------------------------------

class TestMACD:
    def test_columns_created(self):
        df = add_macd(RISING)
        for col in ("MACD", "MACD_Signal", "MACD_Hist"):
            assert col in df.columns

    def test_macd_rising_trend(self):
        df = add_macd(RISING).dropna()
        # In a steadily rising series the fast EMA should be above slow EMA
        assert df["MACD"].iloc[-1] > 0


# ---------------------------------------------------------------------------
# Bollinger Bands
# ---------------------------------------------------------------------------

class TestBollingerBands:
    def test_columns_created(self):
        df = add_bollinger_bands(RISING)
        for col in ("BB_Mid", "BB_Upper", "BB_Lower", "BB_Width"):
            assert col in df.columns

    def test_upper_above_lower(self):
        df = add_bollinger_bands(FLAT).dropna()
        assert (df["BB_Upper"] >= df["BB_Lower"]).all()

    def test_flat_prices_narrow_bands(self):
        df = add_bollinger_bands(FLAT).dropna()
        # Flat price → std ≈ 0 → very narrow bands
        assert df["BB_Width"].iloc[-1] < 0.01


# ---------------------------------------------------------------------------
# add_all_indicators
# ---------------------------------------------------------------------------

class TestAddAllIndicators:
    def test_all_columns_present(self):
        df = add_all_indicators(RISING)
        expected_cols = {
            "SMA_20", "SMA_50", "EMA_12", "EMA_26",
            "RSI", "MACD", "MACD_Signal", "MACD_Hist",
            "BB_Mid", "BB_Upper", "BB_Lower", "BB_Width",
            "Vol_SMA_20",
        }
        assert expected_cols.issubset(df.columns)


# ---------------------------------------------------------------------------
# compute_technical_score
# ---------------------------------------------------------------------------

class TestComputeTechnicalScore:
    def test_returns_required_keys(self):
        result = compute_technical_score(RISING)
        for key in ("score", "rsi_signal", "macd_signal", "bb_signal",
                    "trend_signal", "latest_price", "rsi"):
            assert key in result

    def test_score_in_range(self):
        for df in (RISING, FALLING, FLAT):
            result = compute_technical_score(df)
            assert 0 <= result["score"] <= 100

    def test_signal_values(self):
        result = compute_technical_score(RISING)
        for key in ("rsi_signal", "macd_signal", "bb_signal", "trend_signal"):
            assert result[key] in ("BUY", "SELL", "HOLD")

    def test_bullish_bias_on_rising_prices(self):
        result = compute_technical_score(RISING)
        assert result["score"] >= 50

    def test_bearish_bias_on_falling_prices(self):
        result = compute_technical_score(FALLING)
        assert result["score"] <= 50

    def test_empty_dataframe_returns_defaults(self):
        result = compute_technical_score(pd.DataFrame())
        assert result["score"] == 50.0
        assert result["rsi_signal"] == "HOLD"
