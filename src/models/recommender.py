"""
Recommendation engine – combines technical, fundamental and sentiment
scores into a single composite signal for each requested scenario.

Supported scenarios: ``long_term``, ``short_term``, ``day_trading``.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import config
from src.analysis.fundamental import compute_fundamental_score, extract_fundamentals
from src.analysis.sentiment import compute_sentiment_score
from src.analysis.technical import compute_technical_score
from src.data.fetcher import StockDataFetcher
from src.utils.helpers import get_logger, signal_emoji

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Single-stock analysis
# ---------------------------------------------------------------------------

def analyse_stock(
    ticker: str,
    fetcher: StockDataFetcher,
    scenario: str = "long_term",
    history_period: str = "1y",
) -> Dict:
    """
    Perform a full analysis of *ticker* for the given *scenario*.

    Parameters
    ----------
    ticker         : str  – e.g. 'AAPL'
    fetcher        : StockDataFetcher instance
    scenario       : one of 'long_term', 'short_term', 'day_trading'
    history_period : yfinance period string

    Returns
    -------
    dict with keys: ticker, scenario, composite_score, signal,
                    technical, fundamental, sentiment, fundamentals_data
    """
    weights = config.SCENARIO_WEIGHTS.get(scenario, config.SCENARIO_WEIGHTS["long_term"])

    # --- Fetch & analyse -----------------------------------------------------
    logger.info("[%s] Fetching price history …", ticker)
    history_df = fetcher.get_history(ticker, period=history_period)
    tech = compute_technical_score(history_df) if not history_df.empty else {}
    tech_score = tech.get("score", 50.0)

    logger.info("[%s] Fetching fundamentals …", ticker)
    info = fetcher.get_info(ticker)
    fund_data = extract_fundamentals(info)
    fund = compute_fundamental_score(fund_data)
    fund_score = fund.get("score", 50.0)

    logger.info("[%s] Analysing sentiment …", ticker)
    sent = compute_sentiment_score(ticker)
    sent_score = sent.get("score", 50.0)

    # --- Weighted composite --------------------------------------------------
    composite = (
        weights["technical"] * tech_score
        + weights["fundamental"] * fund_score
        + weights["sentiment"] * sent_score
    )

    if composite >= config.BUY_SCORE_THRESHOLD:
        signal = "BUY"
    elif composite <= config.SELL_SCORE_THRESHOLD:
        signal = "SELL"
    else:
        signal = "HOLD"

    return {
        "ticker": ticker,
        "scenario": scenario,
        "composite_score": round(composite, 2),
        "signal": signal,
        "technical": tech,
        "fundamental": fund,
        "sentiment": sent,
        "fundamentals_data": fund_data,
    }


# ---------------------------------------------------------------------------
# Multi-stock screener / ranker
# ---------------------------------------------------------------------------

def rank_stocks(
    tickers: List[str],
    fetcher: StockDataFetcher,
    scenario: str = "long_term",
    history_period: str = "1y",
    top_n: Optional[int] = None,
) -> List[Dict]:
    """
    Analyse all *tickers* and return them sorted by composite score
    (highest first).

    Parameters
    ----------
    tickers        : list of ticker strings
    fetcher        : StockDataFetcher instance
    scenario       : analysis scenario
    history_period : yfinance period string
    top_n          : if given, return only the top N results

    Returns
    -------
    list of dicts (see ``analyse_stock`` for structure)
    """
    results: List[Dict] = []
    for ticker in tickers:
        try:
            result = analyse_stock(ticker, fetcher, scenario, history_period)
            results.append(result)
        except Exception as exc:
            logger.error("Analysis failed for %s: %s", ticker, exc)

    results.sort(key=lambda r: r["composite_score"], reverse=True)
    if top_n:
        results = results[:top_n]
    return results


# ---------------------------------------------------------------------------
# Summary row builder (used for tabulated output)
# ---------------------------------------------------------------------------

def build_summary_row(result: Dict) -> Dict:
    """Flatten an ``analyse_stock`` result into a single display row."""
    tech = result.get("technical", {})
    fund = result.get("fundamental", {})
    sent = result.get("sentiment", {})
    fd = result.get("fundamentals_data", {})

    return {
        "Ticker":      result.get("ticker", ""),
        "Signal":      signal_emoji(result.get("signal", "HOLD")),
        "Score":       result.get("composite_score", 0),
        "Tech":        tech.get("score", "-"),
        "Fundamental": fund.get("score", "-"),
        "Sentiment":   sent.get("score", "-"),
        "Price":       tech.get("latest_price", "-"),
        "RSI":         tech.get("rsi", "-"),
        "P/E":         fd.get("pe_ratio", "-"),
        "Sector":      fd.get("sector", "-"),
    }
