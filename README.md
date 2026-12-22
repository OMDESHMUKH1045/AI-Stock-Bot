# AI Stock Bot

[![License: MIT](https://img.shields.io/badge/License-MIT-238636)](LICENSE) ![Python](https://img.shields.io/badge/Python-3.12-245997) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-c44240) ![Offline demo](https://img.shields.io/badge/Demo-offline-116466)

Explore how price trends, company financials and headline sentiment contribute to a stock score. Compare a watchlist, filter candidates and estimate the value of hypothetical holdings in Streamlit or the terminal.

[Quick start](#quick-start) · [CLI](#cli) · [Scoring](#scoring) · [Tests](#tests)

## Quick start

Use Python 3.12. From a Linux or macOS terminal run

```bash
git clone https://github.com/OMDESHMUKH1045/AI-Stock-Bot.git
cd AI-Stock-Bot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`.

Open the local URL printed by Streamlit. **Offline demo** starts enabled. Search for **DEMO1**, inspect its chart and select **Run comparison**. The [demo provider](src/data/demo.py) creates three fictional companies, 252 simulated business days per company and sample headlines. It requires no API keys or market feeds.

## CLI

Place `--demo` before the command to stay offline.

```bash
python main.py --demo report --ticker DEMO1
python main.py --demo analyse --scenario short_term --top 2
python main.py --demo screen --max-pe 20 --min-roe 0.10
python main.py --demo portfolio --holdings DEMO1:3 DEMO2:2
```

Use `python main.py screen --help` to list filters. Enter ratios like 10% ROE as `0.10`. The portfolio accepts one positive quantity per symbol. Blank prices indicate missing quotes. Weights require complete prices in a single known currency. No FX conversion or cost basis is assumed.

### External data

Turn off the demo toggle or omit `--demo` to request daily prices and fundamentals via yfinance and news via Yahoo Finance RSS. Examples of ticker formats include `AAPL` and `RELIANCE.NS`. Coverage, availability and delays vary. The optional `NEWS_API_KEY` in a local, untracked `.env` enables NewsAPI first, with RSS as a fallback. Never commit credentials.

```bash
python main.py report --ticker RELIANCE.NS
python main.py analyse --tickers AAPL MSFT --scenario long_term
```

## Scoring

The [scoring engine](src/models/recommender.py) computes a weighted sum of three 0–100 scores using [config.py](config.py).

| Preset | Technical | Fundamental | Sentiment |
| --- | ---: | ---: | ---: |
| long_term | 30% | 50% | 20% |
| short_term | 55% | 20% | 25% |
| day_trading | 70% | 5% | 25% |

All presets use daily bars. Even `day_trading` only changes the weights.

- [Technical](src/analysis/technical.py) combines RSI, MACD, Bollinger Bands and the relative position of moving averages.
- [Fundamental](src/analysis/fundamental.py) evaluates valuation, growth, financial health and profitability. Missing individual inputs contribute no points.
- [Sentiment](src/analysis/sentiment.py) maps average TextBlob headline polarity to 0–100. Headlines can be unrelated to the company or miss financial context.

Default labels are BUY at 60 or above, SELL at 40 or below and HOLD in between. With no usable fundamentals or headlines, a report shows INCOMPLETE and rankings skip that symbol. Insufficient daily history prevents scoring. The [screener](src/models/screener.py) requires evidence for each selected filter.

These labels express hand-written rules. They have no validated predictive accuracy or expected return. This educational project does not connect to a brokerage, place orders or provide personalized investment advice.

## Tests

```bash
python -m pytest -q
```

The [tests](tests) exercise indicator math, scoring, filters, portfolio handling and Streamlit interactions with synthetic inputs. They do not establish live provider availability or trading performance.

## License

The original source code is licensed under the [MIT License](LICENSE). External providers retain their own data rights and usage terms.
