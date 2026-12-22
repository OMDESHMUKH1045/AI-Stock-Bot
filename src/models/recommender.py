"""
Recommendation engine – combines technical, fundamental and sentiment
scores into a single composite signal for each requested scenario.

Supported scenarios: ``long_term``, ``short_term``, ``trend_daily``.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from math import isfinite

import config
from src.analysis.fundamental import compute_fundamental_score, extract_fundamentals
from src.analysis.sentiment import compute_sentiment_score, score_headlines
from src.analysis.technical import compute_technical_score
from src.data.fetcher import StockDataFetcher
from src.data.quality import checked_history
from src.utils.helpers import get_logger, signal_emoji

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Single-stock analysis
# ---------------------------------------------------------------------------

def combine_scores(components, scenario, missing):
    """Apply the same preset, rounding and cutoffs to current and archived data."""
    weights = config.SCENARIO_WEIGHTS[scenario]
    contributions = {k: round(weights[k] * value, 6) for k, value in components.items()}
    composite = round(sum(contributions.values()), 2)
    if missing:
        signal = "INCOMPLETE"
        composite = None
    elif composite >= config.BUY_SCORE_THRESHOLD:
        signal = "BUY"
    elif composite <= config.SELL_SCORE_THRESHOLD:
        signal = "SELL"
    else:
        signal = "HOLD"

    return composite, signal, contributions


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
    scenario       : one of 'long_term', 'short_term', 'trend_daily'
    history_period : yfinance period string

    Returns
    -------
    dict with keys: ticker, scenario, composite_score, signal,
                    technical, fundamental, sentiment, fundamentals_data
    """
    ticker = ticker.strip().upper()
    if scenario == "day_trading":
        scenario = "trend_daily"
    if scenario not in config.SCENARIO_WEIGHTS:
        raise ValueError("Unknown scoring scenario")

    # --- Fetch & analyse -----------------------------------------------------
    logger.info("[%s] Fetching price history …", ticker)
    history_df = fetcher.get_history(ticker, period=history_period)
    history_df = checked_history(history_df, offline=fetcher.offline is True)
    tech = compute_technical_score(history_df)
    if not isfinite(tech.get("latest_price", float("nan"))):
        raise ValueError(f"{ticker}: insufficient valid daily closing prices. Check symbol and data source.")
    tech_score = tech["score"]

    logger.info("[%s] Fetching fundamentals …", ticker)
    info = fetcher.get_info(ticker)
    fund_data = extract_fundamentals(info)
    fund = compute_fundamental_score(fund_data)
    fund_score = fund.get("score", 50.0)

    logger.info("[%s] Analysing sentiment …", ticker)
    if getattr(fetcher, "offline", False) is True:
        sent = score_headlines(fetcher.headlines(ticker), ticker)
    else:
        sent = compute_sentiment_score(ticker)
    sent_score = sent.get("score", 50.0)

    missing = []
    reasons = list(fund["issues"])
    if reasons:
        missing.append("fundamentals")
    if sent.get("headline_count", 0) < config.MIN_HEADLINES:
        missing.append("headlines")
        sent = {**sent, "signal": "INCOMPLETE"}
        reasons.append(f"need {config.MIN_HEADLINES} distinct usable headlines")

    components = {"technical": tech_score, "fundamental": fund_score, "sentiment": sent_score}
    composite, signal, contributions = combine_scores(components, scenario, missing)
    return {
        "ticker": ticker,
        "scenario": scenario,
        "composite_score": composite,
        "missing": missing,
        "reasons": reasons,
        "contributions": {} if missing else contributions,
        "as_of": str(history_df.index[-1])[:10],
        "currency": info.get("currency", "Unknown"),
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
            if result["composite_score"] is not None:
                results.append(result)
            else:
                logger.warning("Skipping %s: missing %s", ticker, result["missing"])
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
        "As of":       result.get("as_of", "-"),
        "Currency":    result.get("currency", "-"),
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
