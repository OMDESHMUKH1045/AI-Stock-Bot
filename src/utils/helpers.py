"""
Shared helper utilities used across the AI-Stock-Bot package.
"""

from __future__ import annotations

import logging
import sys
from datetime import date, timedelta
from typing import List

from tabulate import tabulate


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def get_logger(name: str = "ai_stock_bot") -> logging.Logger:
    """Return a consistently configured logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                              datefmt="%Y-%m-%d %H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


# ---------------------------------------------------------------------------
# Date helpers
# ---------------------------------------------------------------------------

def date_range(days: int) -> tuple[str, str]:
    """Return (start_date_str, end_date_str) for the past *days* calendar days."""
    end = date.today()
    start = end - timedelta(days=days)
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def print_table(rows: List[dict], title: str = "") -> None:
    """Pretty-print a list of dicts as a table."""
    if not rows:
        print("No data to display.")
        return
    if title:
        print(f"\n{'=' * 60}")
        print(f"  {title}")
        print(f"{'=' * 60}")
    print(tabulate(rows, headers="keys", tablefmt="rounded_outline",
                   floatfmt=".2f"))
    print()


def signal_emoji(signal: str) -> str:
    """Return a coloured emoji for a BUY / SELL / HOLD signal."""
    mapping = {
        "BUY": "🟢 BUY",
        "SELL": "🔴 SELL",
        "HOLD": "🟡 HOLD",
    }
    return mapping.get(signal.upper(), signal)
