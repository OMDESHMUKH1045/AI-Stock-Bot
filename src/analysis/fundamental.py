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
    if isinstance(default, float):
        try:
            number = float(val)
        except (TypeError, ValueError, OverflowError):
            return default
        return number if np.isfinite(number) and not isinstance(val, bool) else default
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

# Increasing x coordinates with scores at the low, neutral and high anchors.
# Fixed research heuristics. Missing slots stay neutral to limit sparse-data lift.
GROUPS = {
    "valuation": {"pe_ratio": (10, 25, 50), "peg_ratio": (0.5, 2, 4)},
    "growth": {"revenue_growth": (-0.15, 0.05, 0.30), "earnings_growth": (-0.15, 0.05, 0.30)},
    "health": {"debt_to_equity": (20, 100, 250), "current_ratio": (0.5, 1, 2.5)},
    "quality": {"return_on_equity": (-0.10, 0.10, 0.30), "return_on_assets": (-0.05, 0.05, 0.15)},
}


def compute_fundamental_score(fundamentals: dict) -> dict:
    """Interpolate each of eight inputs, retaining coverage and exclusion reasons."""
    points, groups, unavailable = {}, {}, []
    represented = 0
    issues = []
    for group, metrics in GROUPS.items():
        values = []
        for key, anchors in metrics.items():
            value = _safe(fundamentals, key, float("nan"))
            if key == "debt_to_equity" and value < 0:
                issues.append("negative debt-to-equity requires manual review")
                value = float("nan")
            if not np.isfinite(value) or (group == "valuation" and value <= 0):
                unavailable.append(key)
                continue
            direction = (100, 50, 0) if group == "valuation" or key == "debt_to_equity" else (0, 50, 100)
            points[key] = round(float(np.interp(value, anchors, direction)), 4)
            values.append(points[key])
        represented += bool(values)
        groups[group] = (sum(values) + 50 * (2 - len(values))) / 2
    if len(points) < 4 or represented < 3:
        issues.append("need at least four metrics across three groups")
    return {
        "score": round(sum(groups.values()) / 4, 2),
        "coverage": len(points), "groups": represented,
        "unavailable": unavailable, "issues": issues, "metric_scores": points,
        **{name + "_signal": "BUY" if v >= 60 else "SELL" if v <= 40 else "HOLD"
           for name, v in groups.items()},
    }
