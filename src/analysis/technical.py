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

def compute_technical_score(df: pd.DataFrame) -> Dict[str, float | str]:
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

    df = add_all_indicators(df)
    row = df.iloc[-1]
    required = ["Close", "RSI", "MACD", "MACD_Signal", "BB_Upper", "BB_Lower",
                f"SMA_{config.SMA_SHORT}", f"SMA_{config.SMA_LONG}"]
    if not all(np.isfinite(row[key]) for key in required) or row["Close"] <= 0:
        return _default

    signals: list[int] = []  # +1 = bullish, -1 = bearish, 0 = neutral

    # --- RSI -----------------------------------------------------------------
    rsi = row.get("RSI", 50)
    if rsi < config.RSI_OVERSOLD:
        rsi_signal = "BUY"
        signals.append(1)
    elif rsi > config.RSI_OVERBOUGHT:
        rsi_signal = "SELL"
        signals.append(-1)
    else:
        rsi_signal = "HOLD"
        signals.append(0)

    # --- MACD ----------------------------------------------------------------
    macd_hist = row.get("MACD_Hist", 0)
    macd = row.get("MACD", 0)
    macd_signal_val = row.get("MACD_Signal", 0)
    if macd > macd_signal_val and macd_hist > 0:
        macd_signal = "BUY"
        signals.append(1)
    elif macd < macd_signal_val and macd_hist < 0:
        macd_signal = "SELL"
        signals.append(-1)
    else:
        macd_signal = "HOLD"
        signals.append(0)

    # --- Bollinger Bands -----------------------------------------------------
    close = row.get("Close", row.get("close", float("nan")))
    bb_upper = row.get("BB_Upper", float("nan"))
    bb_lower = row.get("BB_Lower", float("nan"))
    if bb_lower == bb_upper:
        bb_signal = "HOLD"
        signals.append(0)
    elif close <= bb_lower:
        bb_signal = "BUY"
        signals.append(1)
    elif close >= bb_upper:
        bb_signal = "SELL"
        signals.append(-1)
    else:
        bb_signal = "HOLD"
        signals.append(0)

    # --- Trend (SMA crossover) -----------------------------------------------
    sma_s = row.get(f"SMA_{config.SMA_SHORT}", float("nan"))
    sma_l = row.get(f"SMA_{config.SMA_LONG}", float("nan"))
    if not (np.isnan(sma_s) or np.isnan(sma_l)):
        if sma_s > sma_l:
            trend_signal = "BUY"
            signals.append(1)
        elif sma_s < sma_l:
            trend_signal = "SELL"
            signals.append(-1)
        else:
            trend_signal = "HOLD"
            signals.append(0)
    else:
        trend_signal = "HOLD"
        signals.append(0)

    # --- Composite score (0-100) ---------------------------------------------
    raw = sum(signals) / len(signals)       # range [-1, 1]
    score = (raw + 1) / 2 * 100            # map to [0, 100]

    return {
        "score": round(score, 2),
        "rsi_signal": rsi_signal,
        "macd_signal": macd_signal,
        "bb_signal": bb_signal,
        "trend_signal": trend_signal,
        "latest_price": round(float(close), 4) if not np.isnan(close) else float("nan"),
        "rsi": round(float(rsi), 2),
    }
