"""
Global configuration for AI-Stock-Bot.

Edit this file or create a `.env` file in the project root to override
any of the values below.  The `.env` approach is preferred for secrets
(e.g. NEWS_API_KEY) because that file is listed in .gitignore and will
never be committed.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Data defaults
# ---------------------------------------------------------------------------

# Comma-separated list of ticker symbols used when no explicit list is given
DEFAULT_TICKERS = os.getenv(
    "DEFAULT_TICKERS",
    "AAPL,MSFT,GOOGL,AMZN,TSLA,META,NVDA,JPM,JNJ,V",
)

MIN_HEADLINES = 3

# ---------------------------------------------------------------------------
# Technical-analysis parameters
# ---------------------------------------------------------------------------

# Simple / Exponential moving-average windows (days)
SMA_SHORT = int(os.getenv("SMA_SHORT", "20"))
SMA_LONG = int(os.getenv("SMA_LONG", "50"))
EMA_SHORT = int(os.getenv("EMA_SHORT", "12"))
EMA_LONG = int(os.getenv("EMA_LONG", "26"))

# RSI window and thresholds
RSI_WINDOW = int(os.getenv("RSI_WINDOW", "14"))
RSI_OVERSOLD = float(os.getenv("RSI_OVERSOLD", "30"))
RSI_OVERBOUGHT = float(os.getenv("RSI_OVERBOUGHT", "70"))

# MACD signal window
MACD_SIGNAL = int(os.getenv("MACD_SIGNAL", "9"))

# Bollinger Bands window and standard-deviation multiplier
BB_WINDOW = int(os.getenv("BB_WINDOW", "20"))
BB_STD = float(os.getenv("BB_STD", "2"))

# ---------------------------------------------------------------------------
# Recommendation score thresholds
# ---------------------------------------------------------------------------

# Minimum composite score (0-100) to issue a BUY recommendation
BUY_SCORE_THRESHOLD = float(os.getenv("BUY_SCORE_THRESHOLD", "60"))
# Maximum composite score to issue a SELL recommendation
SELL_SCORE_THRESHOLD = float(os.getenv("SELL_SCORE_THRESHOLD", "40"))

# ---------------------------------------------------------------------------
# News / sentiment
# ---------------------------------------------------------------------------

# Optional NewsAPI key (https://newsapi.org/) for richer sentiment data
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")

# Number of news articles to fetch per ticker
NEWS_ARTICLE_LIMIT = int(os.getenv("NEWS_ARTICLE_LIMIT", "10"))

# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

# Each scenario maps to a dict of indicator weights used when computing the
# composite recommendation score.  Weights must sum to 1.0.
SCENARIO_WEIGHTS = {
    "long_term": {
        "fundamental": 0.50,
        "technical": 0.30,
        "sentiment": 0.20,
    },
    "short_term": {
        "fundamental": 0.20,
        "technical": 0.55,
        "sentiment": 0.25,
    },
    "trend_daily": {
        "fundamental": 0.05,
        "technical": 0.70,
        "sentiment": 0.25,
    },
}

if not 0 < RSI_OVERSOLD < RSI_OVERBOUGHT < 100:
    raise ValueError("RSI thresholds must be strictly ordered inside (0, 100)")
if not 0 <= SELL_SCORE_THRESHOLD < BUY_SCORE_THRESHOLD <= 100:
    raise ValueError("Score thresholds must be ordered inside [0, 100]")
if NEWS_ARTICLE_LIMIT < MIN_HEADLINES:
    raise ValueError("News limit must allow at least three headlines")
