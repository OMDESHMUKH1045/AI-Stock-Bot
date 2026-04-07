# AI-Stock-Bot 🤖📈

An AI-powered stock market analysis and recommendation system that evaluates
real-time and historical stock data across multiple investment scenarios.

---

## Features

| Feature | Description |
|---------|-------------|
| **Technical Analysis** | SMA, EMA, RSI, MACD, Bollinger Bands, Volume SMA |
| **Fundamental Analysis** | P/E, PEG, EPS, Revenue/Earnings Growth, Debt-to-Equity, ROE, ROA |
| **Sentiment Analysis** | News headline scoring via Yahoo Finance RSS or NewsAPI |
| **Scenario Recommendations** | Long-term, Short-term, Day-trading signals |
| **Stock Screener** | Filter stocks by any combination of fundamental and technical criteria |
| **Portfolio Tracker** | Market-value snapshot with portfolio weights |

---

## Project Structure

```
AI-Stock-Bot/
├── config.py                  # All tunable parameters
├── main.py                    # CLI entry point
├── streamlit_app.py           # Interactive web UI (Streamlit)
├── requirements.txt
├── src/
│   ├── data/
│   │   └── fetcher.py         # yfinance wrapper (price history + fundamentals)
│   ├── analysis/
│   │   ├── technical.py       # Technical indicators & scoring
│   │   ├── fundamental.py     # Fundamental ratios & scoring
│   │   └── sentiment.py       # News headline sentiment scoring
│   ├── models/
│   │   ├── recommender.py     # Composite recommendation engine
│   │   ├── screener.py        # Rule-based stock screener
│   │   └── portfolio.py       # Portfolio tracker
│   └── utils/
│       └── helpers.py         # Logging, date utils, display helpers
└── tests/                     # Unit tests (all offline, no network required)
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. (Optional) Configure a NewsAPI key for richer sentiment data

Create a `.env` file in the project root:

```
NEWS_API_KEY=your_key_here
```

Get a free key at https://newsapi.org/

---

## Interactive UI (Recommended)

Run the web dashboard:

```bash
streamlit run streamlit_app.py
```

The UI includes four user-friendly tabs:

- **Stock Search** — search any ticker, get full analysis, then choose follow-up actions
- **Market Analysis** — rank tickers by scenario (long-term / short-term / day-trading)
- **Stock Screener** — filter stocks with configurable rules
- **Portfolio** — parse holdings and show current value/weights

---

## CLI Usage

### Analyse and rank stocks

```bash
# Long-term analysis of default tickers
python main.py analyse --scenario long_term

# Short-term analysis of specific tickers, show only top 5
python main.py analyse --tickers AAPL MSFT GOOGL AMZN NVDA \
    --scenario short_term --top 5

# Day-trading signals with verbose per-stock detail
python main.py analyse --tickers TSLA META --scenario day_trading --verbose
```

### Full report for a single stock

```bash
python main.py report --ticker AAPL --scenario long_term
```

Sample output:
```
────────────────────────────────────────────────────────────
  AAPL  |  Long Term  |  Score: 72.5  |  🟢 BUY
────────────────────────────────────────────────────────────

  📉 Technical Analysis
     Score  : 68.75
     Price  : 189.30
     RSI    : 58.4  → HOLD
     MACD   : BUY
     Trend  : BUY
     BB     : HOLD

  📊 Fundamental Analysis
     Score          : 81.25
     Company        : Apple Inc.
     Sector         : Technology
     P/E            : 28.5
     Revenue Growth : 0.08
     ROE            : 1.47
     Valuation      : HOLD
     Growth         : BUY
     Health         : BUY

  📰 Sentiment Analysis
     Score      : 62.5
     Signal     : BUY
     Polarity   : 0.25
     Headlines  : 10
       • Apple reports strong quarterly earnings beating estimates
       • ...
```

### Screen stocks by criteria

```bash
# Value stocks: low P/E, reasonable PEG, growing revenue
python main.py screen --max-pe 25 --max-peg 2 --min-revenue-growth 0.05

# Oversold quality stocks
python main.py screen --max-rsi 35 --min-roe 0.15 --max-debt-to-equity 100

# Bullish momentum
python main.py screen --sma-bullish --macd-bullish
```

### Portfolio tracker

```bash
# Snapshot only
python main.py portfolio --holdings AAPL:10 MSFT:5 TSLA:3

# Snapshot + long-term analysis
python main.py portfolio --holdings AAPL:10 MSFT:5 --scenario long_term
```

---

## Scenarios

The recommendation engine weights the three analysis pillars differently
depending on the investment horizon:

| Scenario | Fundamental | Technical | Sentiment |
|----------|-------------|-----------|-----------|
| `long_term` | 50% | 30% | 20% |
| `short_term` | 20% | 55% | 25% |
| `day_trading` | 5% | 70% | 25% |

Weights and score thresholds can be changed in `config.py` or via environment
variables (see `config.py` for the full list).

---

## Recommendation Signals

| Score | Signal |
|-------|--------|
| ≥ 60 | 🟢 BUY |
| ≤ 40 | 🔴 SELL |
| 40 – 60 | 🟡 HOLD |

---

## Running Tests

```bash
pytest tests/ -v
```

All 57 tests are fully offline (network calls mocked).

---

## Configuration Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `DEFAULT_TICKERS` | AAPL,MSFT,… | Tickers used when none specified |
| `SMA_SHORT` / `SMA_LONG` | 20 / 50 | Moving average windows |
| `RSI_WINDOW` | 14 | RSI period |
| `RSI_OVERSOLD` / `RSI_OVERBOUGHT` | 30 / 70 | RSI thresholds |
| `BB_WINDOW` / `BB_STD` | 20 / 2 | Bollinger Bands parameters |
| `BUY_SCORE_THRESHOLD` | 60 | Min composite score for BUY |
| `SELL_SCORE_THRESHOLD` | 40 | Max composite score for SELL |
| `NEWS_API_KEY` | *(empty)* | Optional NewsAPI key |

---

## Disclaimer

> This tool is for **educational and informational purposes only**.
> It does **not** constitute financial advice. Always do your own research
> before making any investment decisions.
