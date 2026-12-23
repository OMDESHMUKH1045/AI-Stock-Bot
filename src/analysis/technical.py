"""
Technical analysis indicators.

All public functions accept a ``pd.DataFrame`` with at minimum a 'Close'
column (and optionally 'High', 'Low', 'Volume') and return enriched
DataFrames or scalar scores.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

import config


# ---------------------------------------------------------------------------
# Individual indicators
# ---------------------------------------------------------------------------

def add_sma(df: pd.DataFrame, window: int, col: str = "Close") -> pd.DataFrame:
    """Add a Simple Moving Average column ``SMA_{window}``."""
    df = df.copy()
    df[f"SMA_{window}"] = df[col].rolling(window=window).mean()
    return df


def add_ema(df: pd.DataFrame, window: int, col: str = "Close") -> pd.DataFrame:
    """Add an Exponential Moving Average column ``EMA_{window}``."""
    df = df.copy()
    df[f"EMA_{window}"] = df[col].ewm(span=window, adjust=False).mean()
    return df


def add_rsi(
    df: pd.DataFrame,
    window: int = config.RSI_WINDOW,
    col: str = "Close",
) -> pd.DataFrame:
    """Add Relative Strength Index column ``RSI``."""
    df = df.copy()
    delta = df[col].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=window - 1, min_periods=window).mean()
    avg_loss = loss.ewm(com=window - 1, min_periods=window).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    # When avg_loss == 0 (pure gains), RSI = 100
    df["RSI"] = np.where(avg_loss == 0, np.where(avg_gain == 0, 50.0, 100.0), rsi)
    return df


def add_macd(
    df: pd.DataFrame,
    fast: int = config.EMA_SHORT,
    slow: int = config.EMA_LONG,
    signal: int = config.MACD_SIGNAL,
    col: str = "Close",
) -> pd.DataFrame:
    """Add MACD, MACD Signal, and MACD Histogram columns."""
    df = df.copy()
    ema_fast = df[col].ewm(span=fast, adjust=False).mean()
    ema_slow = df[col].ewm(span=slow, adjust=False).mean()
    df["MACD"] = ema_fast - ema_slow
    df["MACD_Signal"] = df["MACD"].ewm(span=signal, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]
    return df


def add_bollinger_bands(
    df: pd.DataFrame,
    window: int = config.BB_WINDOW,
    num_std: float = config.BB_STD,
    col: str = "Close",
) -> pd.DataFrame:
    """Add Bollinger Bands: BB_Mid, BB_Upper, BB_Lower, BB_Width."""
    df = df.copy()
    df["BB_Mid"] = df[col].rolling(window=window).mean()
    std = df[col].rolling(window=window).std()
    df["BB_Upper"] = df["BB_Mid"] + num_std * std
    df["BB_Lower"] = df["BB_Mid"] - num_std * std
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["BB_Mid"]
    return df


def add_volume_sma(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Add a volume SMA column ``Vol_SMA_{window}``."""
    df = df.copy()
    if "Volume" in df.columns:
        df[f"Vol_SMA_{window}"] = df["Volume"].rolling(window=window).mean()
    return df


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Convenience: apply all indicators at once."""
    df = add_sma(df, config.SMA_SHORT)
    df = add_sma(df, config.SMA_LONG)
    df = add_ema(df, config.EMA_SHORT)
    df = add_ema(df, config.EMA_LONG)
    df = add_rsi(df)
    df = add_macd(df)
    df = add_bollinger_bands(df)
    df = add_volume_sma(df)
    return df


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def compute_technical_score(df: pd.DataFrame) -> dict:
    """
    Compute a technical score (0–100) and per-indicator signals.

    Returns a dict with keys:
        score         – composite technical score
        rsi_signal    – BUY / SELL / HOLD
        macd_signal   – BUY / SELL / HOLD
        bb_signal     – BUY / SELL / HOLD
        trend_signal  – BUY / SELL / HOLD
        latest_price  – last closing price
        rsi           – latest RSI value
    """
    _default = {"score": 50.0, "rsi_signal": "HOLD", "macd_signal": "HOLD",
                "bb_signal": "HOLD", "trend_signal": "HOLD",
                "latest_price": float("nan"), "rsi": float("nan")}

    if df.empty or "Close" not in df.columns:
        return _default

    return score_indicator_window(add_all_indicators(df), _default)


def score_indicator_window(df, default=None, *, raw_components=False):
    """Score an enriched trailing window ending at the decision bar."""
    row = df.iloc[-1]
    required = ["Close", "RSI", "MACD", "MACD_Signal", "BB_Upper", "BB_Lower",
                f"SMA_{config.SMA_SHORT}", f"SMA_{config.SMA_LONG}"]
    if not all(np.isfinite(row[key]) for key in required) or row["Close"] <= 0:
        return default

    # Bound all four components to [-1, 1]. Price ratios are scale invariant.
    close = float(row["Close"])
    rsi = float(row["RSI"])
    width = float(row["BB_Upper"] - row["BB_Lower"])
    low, high = config.RSI_OVERSOLD, config.RSI_OVERBOUGHT
    # Directional efficiency: net movement / total travel over the last 20 returns.
    # A straight-line trend suppresses both contrarian votes. No future bars used.
    window = df["Close"].tail(21)
    travel = window.diff().abs().sum()
    efficiency = min(1.0, abs(close - window.iloc[0]) / travel) if travel else 0.0
    components = {
        "rsi": max(0, low - rsi) / low - max(0, rsi - high) / (100 - high),
        "macd": np.tanh(row["MACD_Hist"] / (0.005 * close)),
        "bb": 0 if width <= 0 else np.clip(2 * (row["BB_Mid"] - close) / width, -1, 1),
        "trend": np.tanh((row[f"SMA_{config.SMA_SHORT}"] - row[f"SMA_{config.SMA_LONG}"])
                         / (0.05 * close)),
    }
    for key in ("bb", "rsi"):
        components[key] *= 1 - efficiency
    return {
        "efficiency": round(float(efficiency), 4),
        "score": round(float(50 + 12.5 * sum(components.values())), 2),
        "components": components if raw_components else {k: round(float(v), 4) for k, v in components.items()},
        **{k + "_signal": "BUY" if v > 0.1 else "SELL" if v < -0.1 else "HOLD"
           for k, v in components.items()},
        "latest_price": close, "rsi": round(rsi, 2),
    }
