"""
Stock data fetcher – wraps yfinance to provide historical OHLCV data
and company info/fundamentals.
"""

from __future__ import annotations

import warnings
from time import monotonic
from src.data.quality import checked_history
from typing import Dict, List, Optional

import pandas as pd
import yfinance as yf

from src.utils.helpers import get_logger

logger = get_logger(__name__)


class StockDataFetcher:
    """Fetches price history and fundamental data for a list of tickers."""

    offline = False

    def __init__(self, tickers: List[str]) -> None:
        self.tickers: List[str] = [t.upper().strip() for t in tickers]
        self._cache: Dict[str, tuple[float, pd.DataFrame]] = {}
        self._info_cache: Dict[str, tuple[float, dict]] = {}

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
        now = monotonic()
        cached = self._cache.get(cache_key)
        if cached and now - cached[0] < 300:
            return cached[1].copy()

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
            self._cache[cache_key] = (now, df.copy())
            return df

        except Exception as exc:  # pragma: no cover – network errors
            logger.error("Failed to fetch history for %s: %s", ticker, exc)
            return pd.DataFrame()

    def get_info(self, ticker: str) -> dict:
        """Return fundamental info dict for *ticker*."""
        ticker = ticker.upper()
        now = monotonic()
        cached = self._info_cache.get(ticker)
        if cached and now - cached[0] < 300:
            return cached[1].copy()

        try:
            info = yf.Ticker(ticker).info or {}
            if info:
                self._info_cache[ticker] = (now, info.copy())
            return info
        except Exception as exc:  # pragma: no cover
            logger.error("Failed to fetch info for %s: %s", ticker, exc)
            return {}

    def get_current_price(self, ticker: str) -> Optional[float]:
        """Return the most recent closing price for *ticker*."""
        df = self.get_history(ticker, period="5d")
        try:
            return float(checked_history(df, offline=self.offline)["Close"].iloc[-1])
        except ValueError as exc:
            logger.warning("%s: %s", ticker, exc)
            return None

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
