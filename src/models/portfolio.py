"""Long-only position snapshots. No orders, FX conversion or cost basis."""
from math import isfinite

from src.utils.helpers import print_table


def parse_holdings(items):
    holdings = {}
    for item in items:
        ticker, sep, raw = item.strip().partition(":")
        ticker = ticker.strip().upper()
        if not sep or not ticker or ticker in holdings:
            raise ValueError("Use one TICKER:QTY entry per symbol.")
        try:
            qty = float(raw)
        except ValueError:
            raise ValueError("Quantities must be numbers.") from None
        if not isfinite(qty) or qty <= 0:
            raise ValueError("Quantities must be finite and positive.")
        holdings[ticker] = qty
    if not holdings:
        raise ValueError("Add at least one holding.")
    return holdings


class Portfolio:
    def __init__(self, holdings):
        self.holdings = parse_holdings(f"{t}:{q}" for t, q in holdings.items())

    @property
    def tickers(self):
        return list(self.holdings)

    def snapshot(self, fetcher):
        rows = []
        for ticker, qty in self.holdings.items():
            price = fetcher.get_current_price(ticker)
            currency = fetcher.get_info(ticker).get("currency") or "Unknown"
            if price is None or not isfinite(price) or price <= 0:
                price = None
            rows.append({"Ticker": ticker, "Qty": qty, "Currency": currency,
                         "Price": price, "Value": price * qty if price else None})
        currencies = {row["Currency"] for row in rows}
        comparable = len(currencies) == 1 and "Unknown" not in currencies
        total = sum(row["Value"] or 0 for row in rows)
        complete = comparable and all(row["Value"] is not None for row in rows)
        for row in rows:
            row["Weight %"] = round(row["Value"] / total * 100, 2) if complete and total else None
            if row["Value"] is not None:
                row["Value"] = round(row["Value"], 2)
        return rows

    def print_snapshot(self, fetcher):
        rows = self.snapshot(fetcher)
        print_table(rows, title="Portfolio snapshot")
        if any(r["Weight %"] is None for r in rows):
            print("Weights unavailable. Check for missing quotes or mixed/unknown currencies.")
