"""
Stock screener – filter a universe of tickers by fundamental or
technical criteria before passing them to the recommendation engine.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from src.data.fetcher import StockDataFetcher
from src.data.quality import checked_history
from src.analysis.fundamental import extract_fundamentals
from src.analysis.technical import add_all_indicators
from src.utils.helpers import get_logger

logger = get_logger(__name__)


class StockScreener:
    """
    Filter stocks by customisable fundamental and technical criteria.

    Example
    -------
    >>> screener = StockScreener(fetcher)
    >>> filtered = screener.screen(
    ...     tickers=["AAPL", "MSFT", "TSLA"],
    ...     max_pe=30,
    ...     min_revenue_growth=0.1,
    ...     min_rsi=30,
    ...     max_rsi=70,
    ... )
    """

    def __init__(self, fetcher: StockDataFetcher) -> None:
        self.fetcher = fetcher

    def screen(
        self,
        tickers: List[str],
        # --- Fundamental filters -----------------------------------------
        max_pe: Optional[float] = None,
        min_pe: Optional[float] = None,
        max_peg: Optional[float] = None,
        min_revenue_growth: Optional[float] = None,
        max_debt_to_equity: Optional[float] = None,
        min_current_ratio: Optional[float] = None,
        min_roe: Optional[float] = None,
        # --- Technical filters -------------------------------------------
        min_rsi: Optional[float] = None,
        max_rsi: Optional[float] = None,
        require_sma_bullish: bool = False,
        require_macd_bullish: bool = False,
    ) -> List[Dict]:
        """
        Return a list of tickers that pass all provided filters.

        Each element is a dict with 'ticker' and the fundamental / technical
        snapshot used to evaluate the filters.
        """
        passed: List[Dict] = []

        for ticker in tickers:
            logger.info("Screening %s …", ticker)
            try:
                info = self.fetcher.get_info(ticker)
                fund = extract_fundamentals(info)

                history = self.fetcher.get_history(ticker, period="6mo")
                if history.empty:
                    logger.warning("No history for %s; skipping.", ticker)
                    continue
                ta = add_all_indicators(checked_history(history, offline=self.fetcher.offline is True))
                latest = ta.iloc[-1]
                if not np.isfinite(latest["Close"]) or latest["Close"] <= 0:
                    continue

                if not self._passes_filters(
                    fund, latest,
                    max_pe, min_pe, max_peg,
                    min_revenue_growth, max_debt_to_equity,
                    min_current_ratio, min_roe,
                    min_rsi, max_rsi,
                    require_sma_bullish, require_macd_bullish,
                ):
                    continue

                passed.append({
                    "ticker": ticker,
                    "fundamentals": fund,
                    "latest_row": latest.to_dict() if latest is not None else {},
                })

            except Exception as exc:
                logger.error("Screening error for %s: %s", ticker, exc)

        return passed

    # ------------------------------------------------------------------
    # Internal filter logic
    # ------------------------------------------------------------------

    @staticmethod
    def _passes_filters(
        fund: dict,
        latest,
        max_pe, min_pe, max_peg,
        min_revenue_growth, max_debt_to_equity,
        min_current_ratio, min_roe,
        min_rsi, max_rsi,
        require_sma_bullish, require_macd_bullish,
    ) -> bool:
        def ok(val, lo=None, hi=None) -> bool:
            if val is None or not np.isfinite(val):
                return lo is None and hi is None
            if lo is not None and val < lo:
                return False
            if hi is not None and val > hi:
                return False
            return True

        pe = fund.get("pe_ratio", float("nan"))
        if (min_pe is not None or max_pe is not None) and pe <= 0:
            return False
        if not ok(pe, lo=min_pe, hi=max_pe):
            return False

        peg = fund.get("peg_ratio", float("nan"))
        if max_peg is not None and (peg <= 0 or not ok(peg, hi=max_peg)):
            return False

        rev_g = fund.get("revenue_growth", float("nan"))
        if min_revenue_growth is not None and not ok(rev_g, lo=min_revenue_growth):
            return False

        dte = fund.get("debt_to_equity", float("nan"))
        if max_debt_to_equity is not None and (dte < 0 or not ok(dte, hi=max_debt_to_equity)):
            return False

        cr = fund.get("current_ratio", float("nan"))
        if min_current_ratio is not None and not ok(cr, lo=min_current_ratio):
            return False

        roe = fund.get("return_on_equity", float("nan"))
        if min_roe is not None and not ok(roe, lo=min_roe):
            return False

        if latest is not None:
            rsi = latest.get("RSI", float("nan"))
            if not ok(rsi, lo=min_rsi, hi=max_rsi):
                return False

            if require_sma_bullish:
                from config import SMA_SHORT, SMA_LONG
                sma_s = latest.get(f"SMA_{SMA_SHORT}", float("nan"))
                sma_l = latest.get(f"SMA_{SMA_LONG}", float("nan"))
                if not (np.isfinite(sma_s) and np.isfinite(sma_l) and sma_s > sma_l):
                    return False

            if require_macd_bullish:
                macd = latest.get("MACD", float("nan"))
                macd_sig = latest.get("MACD_Signal", float("nan"))
                if not (np.isfinite(macd) and np.isfinite(macd_sig) and macd > macd_sig):
                    return False

        return True
