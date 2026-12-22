"""Deterministic, fictional daily data. No network fallback."""
import numpy as np
import pandas as pd

from src.data.fetcher import StockDataFetcher

SYMBOLS = ("DEMO1", "DEMO2", "DEMO3")


class DemoFetcher(StockDataFetcher):
    offline = True

    def get_history(self, ticker, period="1y", start=None, end=None):
        if ticker.upper() not in SYMBOLS:
            return pd.DataFrame()
        i = SYMBOLS.index(ticker.upper())
        days = np.arange(252)
        close = 90 + (0.15 - i * 0.12) * days + 3 * np.sin(days / 5 + i)
        frame = pd.DataFrame(
            {"Close": close, "Volume": 100000 + days * 20},
            index=pd.bdate_range(end="2025-12-31", periods=len(days)),
        )
        if start or end:
            return frame.loc[start:end]
        return frame.tail({"5d": 5, "6mo": 126}.get(period, 252))

    def get_info(self, ticker):
        if ticker.upper() not in SYMBOLS:
            return {}
        i = SYMBOLS.index(ticker.upper())
        return {
            "longName": f"Fictional company {i + 1}", "currency": "USD",
            "sector": ("Industry", "Retail", "Technology")[i],
            "trailingPE": (13, 22, 45)[i], "pegRatio": (0.8, 1.5, 4)[i],
            "revenueGrowth": (0.25, 0.08, -0.1)[i],
            "earningsGrowth": (0.22, 0.07, -0.2)[i],
            "returnOnEquity": (0.24, 0.12, -0.07)[i],
            "returnOnAssets": (0.15, 0.06, -0.02)[i],
            "debtToEquity": (25, 70, 170)[i], "currentRatio": (2.2, 1.3, 0.6)[i],
        }

    def headlines(self, ticker):
        return [["Excellent results and strong demand", "Good growth continues", "Successful expansion announced"],
                ["Quarterly results published", "Board meeting scheduled", "Annual report filed"],
                ["Poor results and weak demand", "Terrible loss reported", "Sales disappoint investors"]][SYMBOLS.index(ticker.upper())]
