"""
Stock data fetcher – wraps yfinance to provide historical OHLCV data
and company info/fundamentals.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional

import pandas as pd
import yfinance as yf

from src.utils.helpers import get_logger

logger = get_logger(__name__)


class StockDataFetcher:
    """Fetches price history and fundamental data for a list of tickers."""

    def __init__(self, tickers: List[str]) -> None:
        self.tickers: List[str] = [t.upper().strip() for t in tickers]
        self._cache: Dict[str, pd.DataFrame] = {}
        self._info_cache: Dict[str, dict] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_history(
        self,
        ticker: str,
        period: str = "1y",
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Return OHLCV data for *ticker*.

        Parameters
        ----------
        ticker : str
        period : str
            yfinance period string (e.g. '1d', '5d', '1mo', '3mo', '6mo',
            '1y', '2y', '5y', 'ytd', 'max').  Ignored when *start* is given.
        start  : str, optional
            ISO date string, e.g. '2023-01-01'.
        end    : str, optional
            ISO date string.  Defaults to today when *start* is given.
        """
        ticker = ticker.upper()
        cache_key = f"{ticker}_{period}_{start}_{end}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        try:
            obj = yf.Ticker(ticker)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if start:
                    df = obj.history(start=start, end=end)
                else:
                    df = obj.history(period=period)

            if df.empty:
                logger.warning("No price data returned for %s", ticker)
                return pd.DataFrame()

            df.index = pd.to_datetime(df.index)
            self._cache[cache_key] = df
            return df

        except Exception as exc:  # pragma: no cover – network errors
            logger.error("Failed to fetch history for %s: %s", ticker, exc)
            return pd.DataFrame()

    def get_info(self, ticker: str) -> dict:
        """Return fundamental info dict for *ticker*."""
        ticker = ticker.upper()
        if ticker in self._info_cache:
            return self._info_cache[ticker]

        try:
            info = yf.Ticker(ticker).info or {}
            self._info_cache[ticker] = info
            return info
        except Exception as exc:  # pragma: no cover
            logger.error("Failed to fetch info for %s: %s", ticker, exc)
            return {}

    def get_current_price(self, ticker: str) -> Optional[float]:
        """Return the most recent closing price for *ticker*."""
        df = self.get_history(ticker, period="5d")
        if df.empty:
            return None
        return float(df["Close"].iloc[-1])

    def get_multiple_histories(
        self,
        period: str = "1y",
    ) -> Dict[str, pd.DataFrame]:
        """Fetch histories for all tickers in *self.tickers*."""
        result: Dict[str, pd.DataFrame] = {}
        for ticker in self.tickers:
            logger.info("Fetching data for %s …", ticker)
            result[ticker] = self.get_history(ticker, period=period)
        return result
