"""
Portfolio tracker – tracks a set of holdings and shows P&L, weights,
and per-stock signals.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from src.data.fetcher import StockDataFetcher
from src.utils.helpers import get_logger, print_table, signal_emoji

logger = get_logger(__name__)


class Portfolio:
    """
    Lightweight in-memory portfolio.

    Parameters
    ----------
    holdings : dict mapping ticker → quantity (number of shares)
    """

    def __init__(self, holdings: Dict[str, float]) -> None:
        self.holdings: Dict[str, float] = {
            t.upper(): qty for t, qty in holdings.items()
        }

    @property
    def tickers(self) -> List[str]:
        return list(self.holdings.keys())

    def snapshot(self, fetcher: StockDataFetcher) -> List[Dict]:
        """
        Return a list of per-holding dicts with current price and market value.
        """
        rows: List[Dict] = []
        total_value = 0.0

        for ticker, qty in self.holdings.items():
            price = fetcher.get_current_price(ticker)
            if price is None:
                logger.warning("Could not fetch price for %s", ticker)
                price = 0.0
            value = price * qty
            total_value += value
            rows.append({
                "Ticker":  ticker,
                "Qty":     qty,
                "Price":   round(price, 2),
                "Value":   round(value, 2),
            })

        # Add weight column
        for row in rows:
            row["Weight %"] = (
                round(row["Value"] / total_value * 100, 2) if total_value else 0.0
            )

        return rows

    def print_snapshot(self, fetcher: StockDataFetcher) -> None:
        rows = self.snapshot(fetcher)
        print_table(rows, title="Portfolio Snapshot")
