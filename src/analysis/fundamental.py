"""
Fundamental analysis – extracts and scores key financial ratios from
yfinance's info dictionary.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from src.utils.helpers import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _safe(info: dict, key: str, default=None):
    """Return info[key] or *default* if missing / None."""
    val = info.get(key)
    return default if val is None else val


# ---------------------------------------------------------------------------
# Fundamental metrics extraction
# ---------------------------------------------------------------------------

def extract_fundamentals(info: dict) -> Dict[str, float | str]:
    """
    Parse the yfinance info dict and return a cleaned fundamentals dict.

    Keys returned (all numeric unless noted):
        company_name, sector, industry,
        market_cap, pe_ratio, forward_pe, peg_ratio, eps,
        revenue_growth, earnings_growth,
        debt_to_equity, current_ratio,
        return_on_equity, return_on_assets,
        dividend_yield, beta,
        52_week_high, 52_week_low,
        analyst_target_price, recommendation_mean
    """
    return {
        "company_name":        _safe(info, "longName", "N/A"),
        "sector":              _safe(info, "sector", "N/A"),
        "industry":            _safe(info, "industry", "N/A"),
        "market_cap":          _safe(info, "marketCap", float("nan")),
        "pe_ratio":            _safe(info, "trailingPE", float("nan")),
        "forward_pe":          _safe(info, "forwardPE", float("nan")),
        "peg_ratio":           _safe(info, "pegRatio", float("nan")),
        "eps":                 _safe(info, "trailingEps", float("nan")),
        "revenue_growth":      _safe(info, "revenueGrowth", float("nan")),
        "earnings_growth":     _safe(info, "earningsGrowth", float("nan")),
        "debt_to_equity":      _safe(info, "debtToEquity", float("nan")),
        "current_ratio":       _safe(info, "currentRatio", float("nan")),
        "return_on_equity":    _safe(info, "returnOnEquity", float("nan")),
        "return_on_assets":    _safe(info, "returnOnAssets", float("nan")),
        "dividend_yield":      _safe(info, "dividendYield", float("nan")),
        "beta":                _safe(info, "beta", float("nan")),
        "52_week_high":        _safe(info, "fiftyTwoWeekHigh", float("nan")),
        "52_week_low":         _safe(info, "fiftyTwoWeekLow", float("nan")),
        "analyst_target":      _safe(info, "targetMeanPrice", float("nan")),
        "recommendation_mean": _safe(info, "recommendationMean", float("nan")),
    }


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def compute_fundamental_score(fundamentals: dict) -> Dict[str, float | str]:
    """
    Score a stock's fundamentals on a 0–100 scale.

    The scoring heuristics are intentionally simple and rule-based; they
    provide a consistent, explainable baseline rather than a trained model.

    Returns a dict with keys:
        score             – composite fundamental score (0-100)
        valuation_signal  – BUY / SELL / HOLD based on P/E + PEG
        growth_signal     – BUY / SELL / HOLD based on revenue/earnings growth
        health_signal     – BUY / SELL / HOLD based on debt & current ratio
        quality_signal    – BUY / SELL / HOLD based on ROE / ROA
    """
    signals: list[int] = []

    # --- Valuation -----------------------------------------------------------
    pe = fundamentals.get("pe_ratio", float("nan"))
    peg = fundamentals.get("peg_ratio", float("nan"))
    val_pts = 0
    if not np.isnan(pe) and pe > 0:
        if pe < 15:
            val_pts += 2
        elif pe < 25:
            val_pts += 1
        elif pe > 40:
            val_pts -= 1
    if not np.isnan(peg) and peg > 0:
        if peg < 1:
            val_pts += 2
        elif peg < 2:
            val_pts += 1
        elif peg > 3:
            val_pts -= 1
    if val_pts >= 2:
        valuation_signal = "BUY"
        signals.append(1)
    elif val_pts <= -1:
        valuation_signal = "SELL"
        signals.append(-1)
    else:
        valuation_signal = "HOLD"
        signals.append(0)

    # --- Growth --------------------------------------------------------------
    rev_growth = fundamentals.get("revenue_growth", float("nan"))
    earn_growth = fundamentals.get("earnings_growth", float("nan"))
    growth_pts = 0
    if not np.isnan(rev_growth):
        if rev_growth > 0.20:
            growth_pts += 2
        elif rev_growth > 0.05:
            growth_pts += 1
        elif rev_growth < 0:
            growth_pts -= 1
    if not np.isnan(earn_growth):
        if earn_growth > 0.20:
            growth_pts += 2
        elif earn_growth > 0.05:
            growth_pts += 1
        elif earn_growth < 0:
            growth_pts -= 1
    if growth_pts >= 2:
        growth_signal = "BUY"
        signals.append(1)
    elif growth_pts <= -1:
        growth_signal = "SELL"
        signals.append(-1)
    else:
        growth_signal = "HOLD"
        signals.append(0)

    # --- Financial health (debt + liquidity) ---------------------------------
    dte = fundamentals.get("debt_to_equity", float("nan"))
    cr = fundamentals.get("current_ratio", float("nan"))
    health_pts = 0
    if not np.isnan(dte):
        if dte < 50:
            health_pts += 2
        elif dte < 100:
            health_pts += 1
        elif dte > 200:
            health_pts -= 1
    if not np.isnan(cr):
        if cr > 2:
            health_pts += 2
        elif cr > 1:
            health_pts += 1
        elif cr < 1:
            health_pts -= 1
    if health_pts >= 2:
        health_signal = "BUY"
        signals.append(1)
    elif health_pts <= -1:
        health_signal = "SELL"
        signals.append(-1)
    else:
        health_signal = "HOLD"
        signals.append(0)

    # --- Quality (ROE / ROA) -------------------------------------------------
    roe = fundamentals.get("return_on_equity", float("nan"))
    roa = fundamentals.get("return_on_assets", float("nan"))
    quality_pts = 0
    if not np.isnan(roe):
        if roe > 0.20:
            quality_pts += 2
        elif roe > 0.10:
            quality_pts += 1
        elif roe < 0:
            quality_pts -= 1
    if not np.isnan(roa):
        if roa > 0.10:
            quality_pts += 2
        elif roa > 0.05:
            quality_pts += 1
        elif roa < 0:
            quality_pts -= 1
    if quality_pts >= 2:
        quality_signal = "BUY"
        signals.append(1)
    elif quality_pts <= -1:
        quality_signal = "SELL"
        signals.append(-1)
    else:
        quality_signal = "HOLD"
        signals.append(0)

    # --- Composite score (0-100) ---------------------------------------------
    raw = sum(signals) / len(signals)
    score = (raw + 1) / 2 * 100

    return {
        "score": round(score, 2),
        "valuation_signal": valuation_signal,
        "growth_signal": growth_signal,
        "health_signal": health_signal,
        "quality_signal": quality_signal,
    }
