"""
Sentiment analysis – fetches recent news headlines for a ticker and
scores the overall market sentiment using TextBlob polarity analysis.

If a NEWS_API_KEY is configured the module uses the NewsAPI; otherwise it
falls back to a lightweight RSS feed from Yahoo Finance.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import urllib.request
from urllib.parse import quote_plus
from typing import Dict, List
from xml.etree import ElementTree

from textblob import TextBlob

import config
from src.utils.helpers import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Headline fetching
# ---------------------------------------------------------------------------

def recent_publication(stamp, now=None):
    """Accept timezone-aware RSS or ISO timestamps from the preceding seven days."""
    if not isinstance(stamp, str) or not stamp.strip():
        return False
    try:
        try:
            when = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        except ValueError:
            when = parsedate_to_datetime(stamp)
        if when.tzinfo is None:
            return False
        age = (now or datetime.now(timezone.utc)) - when
        return timedelta(0) <= age <= timedelta(days=7)
    except (ValueError, TypeError, OverflowError):
        return False


def _fetch_via_newsapi(ticker: str, limit: int) -> List[str]:
    """Fetch headlines using the NewsAPI (requires API key)."""
    try:
        import json
        url = (
            f"https://newsapi.org/v2/everything"
            f"?q={quote_plus(ticker)}&sortBy=publishedAt&pageSize={limit}"
            "&language=en"
        )
        request = urllib.request.Request(url, headers={"X-Api-Key": config.NEWS_API_KEY})
        with urllib.request.urlopen(request, timeout=10) as resp:
            data = json.loads(resp.read())
        return [a["title"] for a in data.get("articles", [])
                if a.get("title") and recent_publication(a.get("publishedAt"))]
    except Exception as exc:
        logger.warning("NewsAPI fetch failed for %s: %s", ticker, exc)
        return []


def _fetch_via_rss(ticker: str, limit: int) -> List[str]:
    """Fetch headlines from Yahoo Finance RSS feed (no key required)."""
    try:
        url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={quote_plus(ticker)}&region=US&lang=en-US"
        with urllib.request.urlopen(url, timeout=10) as resp:  # nosec B310
            raw = resp.read()
        root = ElementTree.fromstring(raw)
        titles: List[str] = []
        for item in root.iter("item"):
            title = item.findtext("title") or ""
            if title and recent_publication(item.findtext("pubDate")):
                titles.append(title)
            if len(titles) >= limit:
                break
        return titles
    except Exception as exc:
        logger.warning("RSS fetch failed for %s: %s", ticker, exc)
        return []


def fetch_headlines(ticker: str, limit: int = config.NEWS_ARTICLE_LIMIT) -> List[str]:
    """
    Return up to *limit* recent news headlines for *ticker*.

    Uses NewsAPI when a key is configured, falls back to Yahoo Finance RSS.
    """
    if config.NEWS_API_KEY:
        headlines = _fetch_via_newsapi(ticker, limit)
        if headlines:
            return headlines
    return _fetch_via_rss(ticker, limit)


# ---------------------------------------------------------------------------
# Sentiment scoring
# ---------------------------------------------------------------------------

def _clean(text: str) -> str:
    """Remove HTML entities and extra whitespace."""
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"&[a-z]+;", " ", text)
    return text.strip()


def compute_sentiment_score(ticker: str) -> Dict[str, float | str | list]:
    """
    Compute an overall sentiment score (0–100) and signal for *ticker*.

    Returns a dict with keys:
        score          – 0 (very negative) to 100 (very positive)
        signal         – BUY / SELL / HOLD
        polarity       – raw TextBlob polarity mean (−1 to 1)
        subjectivity   – raw TextBlob subjectivity mean (0 to 1)
        headline_count – number of headlines analysed
        headlines      – list of headline strings used
    """
    return score_headlines(fetch_headlines(ticker), ticker)


def score_headlines(headlines, ticker):
    """Score supplied headlines without making a network request."""

    unique = {}
    for raw in headlines:
        if not isinstance(raw, str):
            continue
        title = " ".join(_clean(raw).split())
        key = " ".join(re.findall(r"\w+", title.casefold()))
        if key and key != "removed":
            unique.setdefault(key, title)
    headlines = list(unique.values())[:config.NEWS_ARTICLE_LIMIT]
    if not headlines:
        logger.info("No headlines found for %s; defaulting to neutral sentiment.", ticker)
        return {
            "score": 50.0,
            "signal": "HOLD",
            "polarity": 0.0,
            "subjectivity": 0.5,
            "headline_count": 0,
            "headlines": [],
        }

    polarities: list[float] = []
    subjectivities: list[float] = []
    for headline in headlines:
        blob = TextBlob(_clean(headline))
        polarities.append(blob.sentiment.polarity)
        subjectivities.append(blob.sentiment.subjectivity)

    mean_polarity = sum(polarities) / len(polarities)
    mean_subjectivity = sum(subjectivities) / len(subjectivities)

    # Map polarity [-1, 1] → score [0, 100]
    # Shrink small samples toward neutral. The report separately gates coverage.
    score = 50 + 50 * mean_polarity * len(headlines) / (len(headlines) + 5)

    if len(headlines) < config.MIN_HEADLINES:
        signal = "INCOMPLETE"
    elif mean_polarity > 0.1:
        signal = "BUY"
    elif mean_polarity < -0.1:
        signal = "SELL"
    else:
        signal = "HOLD"

    return {
        "score": round(score, 2),
        "signal": signal,
        "polarity": round(mean_polarity, 4),
        "subjectivity": round(mean_subjectivity, 4),
        "headline_count": len(headlines),
        "headlines": headlines,
    }
