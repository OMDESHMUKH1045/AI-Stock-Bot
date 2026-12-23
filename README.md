# AI Stock Bot

[![License: MIT](https://img.shields.io/badge/License-MIT-238636)](LICENSE) ![Python](https://img.shields.io/badge/Python-3.12-245997) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-c44240) ![Offline demo](https://img.shields.io/badge/Demo-offline-116466)

Explore how price trends, company financials and headline sentiment contribute to a stock score. Compare a watchlist, filter candidates and estimate the value of hypothetical holdings in Streamlit or the terminal.

[Quick start](#quick-start) · [CLI](#cli) · [Scoring](#scoring) · [Backtests](#historical-backtests) · [Tests](#tests)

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
| trend_daily | 70% | 5% | 25% |

All presets use daily bars. The CLI still accepts `day_trading` as an alias for `trend_daily`. No intraday feed is used. The presets change weights only.

### Reading the score

- [Technical](src/analysis/technical.py) starts at 50. Each of four components adds up to ±12.5 points. MACD histogram and moving-average spread are normalized by 0.5% and 5% of the closing price respectively, then bounded with tanh. RSI measures how far the reading sits outside the configured thresholds. The Bollinger component measures distance from the band midpoint in half-band units. Both contrarian components are multiplied by one minus directional efficiency (absolute net move divided by total absolute movement over 20 returns). A one-way price path suppresses both contrarian components.
- [Fundamental](src/analysis/fundamental.py) averages eight equally weighted metrics. Each interpolates between three explicit anchors in `GROUPS`, clamped at the endpoints. Missing metrics and nonpositive valuation multiples occupy neutral slots at 50. At least four usable inputs spanning three groups are required. Negative debt-to-equity blocks the composite for manual review.
- [Sentiment](src/analysis/sentiment.py) accepts dated news from the preceding seven days. Empty, removed and duplicate titles are discarded after normalization. At least three distinct titles are required. The score is `50 + 50 × mean TextBlob polarity × n / (n + 5)`, where n is the number of retained titles. This shrinks small samples toward neutral. Headlines can still be unrelated or misread.

The report shows the available evidence and weighted point contributions. The rounded total maps to BUY at 60 or above, SELL at 40 or below and HOLD in between. With insufficient company or news data, the report shows INCOMPLETE and rankings exclude the symbol. A component score alone cannot qualify a symbol.

### Data checks and limits

[Daily price checks](src/data/quality.py) require positive finite closes, unique ordered dates and gaps of at most seven calendar days. The newest external bar must be between zero and seven days old. This is a rough age check, not an exchange calendar. Fixed demo dates bypass the current-date check. Indicators need sufficient history (50 bars by default). Live price and company lookups are cached for five minutes per fetcher. The cache age says nothing about the publication date of company financials.

The [screener](src/models/screener.py) requires evidence for each active filter. A P/E or PEG filter excludes nonpositive multiples. A debt ceiling excludes negative debt-to-equity. Screening is independent of the composite.

These are experimental heuristics. The presets have no historical calibration, sector adjustment or demonstrated out-of-sample edge. The weights and scores do not estimate probabilities or expected returns. The application does not place orders.

## Historical backtests

Open **Backtest** in Streamlit for a synthetic run or turn off demo mode to upload a CSV. Uploads are used for that session only. The CLI also supports a persistent local SQLite archive. From the project root:

```bash
python main.py --demo backtest
python main.py --demo history --ticker DEMO1
python main.py history --list
```

To archive external daily closes, choose one of the two sources below. The download uses yfinance with auto-adjustment and an exclusive end date. CSV input requires ascending dates and positive, consistently adjusted closes. Include prior history for indicator warm-up.

```bash
python main.py history --ticker SPY --download --start 2020-07-01 --end 2026-01-01
python main.py history --ticker SPY --csv prices.csv --source "adjusted daily CSV"
python main.py backtest --dataset SNAPSHOT_ID --start 2021-01-01 --end 2025-12-31 --capital 10000 --fee-bps 5 --slippage-bps 5 --export .research/run01
```

Replace SNAPSHOT_ID with the ID from import. The replay dates are inclusive. Each new export directory contains daily.csv, trades.csv and summary.csv. Existing directories are protected. Use `--db PATH` to override `.research/history.sqlite3`. Duplicate imports with the same symbol, source and normalized observations share an ID. Changed histories get new IDs. Keep the snapshot, code revision and configuration together for reproducibility.

### Input and timing

- For a price-only replay, use CSV columns `Date,Close` with dates like `2025-01-02`. The default mode scores technical indicators alone. It does not estimate news or financials.
- For `--mode long_term`, `short_term` or `trend_daily`, supply three additional CSV columns per decision day. `AvailableOn` is the YYYY-MM-DD availability date of the combined snapshot, one to seven days before the decision. `Info` is a JSON object with the original provider fields used in [fundamental.py](src/analysis/fundamental.py). `Headlines` is a JSON array of titles. Use CSV quoting for JSON. Leave all three fields empty for an absent snapshot. See the [synthetic example and tests](tests/test_backtest.py).
- Use only information actually published by the declared cutoff, including the news window and financial revisions known then. The software validates supplied dates and structure but cannot verify provenance or individual headline timestamps in these snapshots. No current data is fetched during replay.
- Indicators warm up before evaluation. Start flat. A score at or above the BUY threshold schedules investment of all cash at the next close. SELL exits at the next close. HOLD or INCOMPLETE leaves the position unchanged. Repeated signals do not add leverage. No entry is allowed on the final close, which liquidates open positions.
- Buy-and-hold purchases the same asset on the first possible execution date and exits on the final close. Both paths assume fractional units, no cash yield, and additive proportional fees and slippage on traded value. One basis point equals 0.01%. Adjusted close is a proxy for execution. Taxes, capacity, currency conversion and separate dividends are excluded.
- Drawdown uses the running equity peak. Sharpe uses daily returns, zero risk-free rate and 252 sessions per year. CAGR requires at least one year. Undefined ratios are blank. These are single-asset simulations without optimization, portfolio weighting or survivorship correction.

## Multi-symbol robustness study

Archive one snapshot per symbol with earlier history for warm-up. Use a separate database for each study or choose specific snapshots with `--ids ID1 ID2 ...`. Select assets with common opening and closing sessions and consistent units, adjustment policy and data provenance.

```bash
python main.py study --db .research/study.sqlite3 --start 2021-01-01 --end 2025-12-31 --holdout-end 2026-12-18 --export .research/comparison
```

This offline command reads the local database and writes a new directory. The baseline spans whole calendar years. The optional holdout starts the day after that period. The study reuses the technical score only and leaves the active configuration unchanged. Record your config and code revision alongside any results.

- Each run starts flat with 10,000 per asset. The baseline uses five basis points each for fees and slippage per fill. Stress tests use zero and 25 basis points total per side.
- One-year periods start each quarter and reset positions to cash. January starts are labelled year, and the remaining starts are labelled offset. These overlapping windows are sensitivity checks, not independent samples. The holdout also restarts flat.
- Each instrument uses its own observed sessions. No prices are imputed. Dates absent relative to the union calendar appear in gaps.csv. The study rejects short histories, warm-up in the evaluation window and mismatched basket endpoints.
- results.csv contains per-symbol metrics, summary.csv contains equal-initial-weight comparisons, and datasets.csv identifies the archived inputs. trades.csv and basket.csv cover the baseline and holdout. Basket equity represents the mean of independent accounts at common marks without rebalancing. Each account is compared with holding its own asset. Costs are included on both sides of the comparison.
- The engine checks each equity series against a second calculation using lagged position changes and reconciles realized profit with the ending balance. Survivorship, adjusted price revisions, overlapping ETFs and correlated constituents limit interpretation. Cash earns zero. Compare drawdowns alongside returns.

## Indicator attribution

Run this offline diagnostic on the same archive and dates as the broader study.

```bash
python main.py study --indicators --db .research/study.sqlite3 --start 2021-01-01 --end 2025-12-31 --holdout-end 2026-12-18 --export .research/attribution
```

Each full period, calendar year and optional holdout starts in cash. All variants retain the configured cutoffs and 10 bp per fill. The four votes are RSI, MACD histogram, Bollinger Bands (bb) and moving-average spread (trend). RSI and bb retain the production trend-efficiency adjustment. Scores use unrounded votes before final rounding.

| Variant | Score |
|---|---|
| full | Production technical score |
| only | 50 plus 50 times one vote |
| without | 50 plus 12.5 times the sum of the remaining votes |
| rescaled_without | 50 plus 50 times the average of the remaining votes |

In summary.csv and results.csv, positive deltas mean that the variant earned more than the full strategy in percentage points. BeatFull counts assets improved. Compare exposure and trades as changing the scale affects threshold crossings. Basket paths cover the baseline and holdout.

correlations.csv gives per-symbol Spearman correlations of votes or the full score with gross returns from the next observed close through 5 or 20 sessions later. Targets stop at window boundaries. Blank values indicate insufficient pairs or constant inputs. These overlapping forward returns are for diagnostics only and never feed trading decisions. Repeated comparisons and previously inspected holdouts require fresh validation before adopting any changes.

## Regime comparison and annual walk-forward test

This research command uses one local archive with a single snapshot per symbol. Choose a January 1 start, at least 63 previous sessions for warm-up, two complete training years and a subsequent test period. The optional CSV must have Symbol and Sector columns. No API keys, new dependencies or production setting changes are required.

```bash
python main.py regimes --db .research/study.sqlite3 --start 2021-01-01 --end 2026-12-18 --sectors universe.csv --export .research/regimes
```

Open `report.html` locally to compare strategies, annual results, drawdowns and costs. The report embeds data and runs offline. Keep the underlying data and reports private when provider terms require it.

| Policy | Decision after the observed close |
|---|---|
| full | Existing four-vote technical score |
| no_trend | Score of 50 plus 50 times the mean of RSI, MACD and Bollinger votes. RSI and Bollinger still use directional efficiency. |
| regime | Apply the stock-specific state rule below |
| sma50 | Buy above the trailing 50-session mean, otherwise exit |
| hold | Buy at the first eligible execution and hold to the last close |

**State rule.** Classify each stock independently. Use the sample standard deviation of daily log returns over 20 and 63 sessions. When the longer volatility is positive and the shorter is at least 1.5 times as large, exit for stress. Otherwise compare the trailing 63-session log return with ±0.75 times the longer volatility times √63. Buy above the band, exit below it and use no_trend inside it. A neutral signal keeps the current position. These are experimental assumptions. The state is known only after the close and trades execute on the next observed close.

**Evaluation.** Continuous full-period paths pay 10 basis points per side and repeat at 0 and 25. Each year also runs independently at 10 basis points with fresh cash, final liquidation and earlier prices available for indicator warm-up. After two full years, each January selects the policy with the highest arithmetic mean of all preceding annual equal-weight returns, including the passive control. Ties follow the table order. The choice applies to all symbols for that fold. No current-year returns enter that choice. This historical replay cannot remove bias from survivorship, previously inspected periods or the choice of candidate rules.

**Outputs.** The summary and results CSVs contain window metrics. MatchedPassive sets a passive starting weight per symbol equal to its realized fraction of eligible close-to-close intervals invested. TimingPP is the return difference in percentage points. This diagnostic uses hindsight. The separate 40% and 60% passive allocations in risk.csv start at fixed weights with zero cash yield, without rebalancing. Basket paths, trades, daily states, risk and one-at-a-time exclusions use the continuous 10 bp run. Basket drawdowns use common observation dates only. The export also includes the fold decisions, dataset IDs and missing dates relative to the union calendar.

## Entry and exit timing

Use two offline archives with distinct symbols, one snapshot per symbol, matching endpoints and enough earlier prices to warm the 63-session rule. The first two complete calendar years are reserved for initial selection.

```bash
python main.py timing --db original54/history.sqlite3 --check-db new22/history.sqlite3 --start 2021-01-01 --end 2026-12-18 --export timing-results
```

This command keeps the three-vote score from the regime comparison and uses explicit research thresholds independent of live recommendation settings. The control buys at 60 or above and exits at 40 or below. The nine threshold pairs cross entries of 55, 60 and 65 with exits of 35, 40 and 45. Four additional rules change one behavior at a time at 60/40. They require two consecutive buy or sell signals, or postpone the first sell by 5 or 20 observed sessions. Pending exits ignore later signals. Each window starts flat with no pending orders. Decisions execute at the following observed close. Any remaining position closes on the final day.

- results.csv and summary.csv cover the continuous run at 0, 10 and 25 basis points per side and independent annual resets at 10. basket.csv tracks equal-starting-capital accounts at common dates at 10 basis points. Cash earns zero.
- walk_forward.csv chooses the highest arithmetic mean annual return across completed years on the first archive only. Ties prefer the control then declaration order. The chosen rule applies to both groups during the next year, including a partial final year. Buy-and-hold remains a separate benchmark. The comparison group is excluded from selection but can share market conditions and prior research exposure.
- events.csv measures the underlying price change 5 and 20 sessions after each control fill. Final-close sales are excluded. Incomplete horizons are blank. These overlapping outcomes ignore intervening trades.
- rotations.csv compares the actual continuous strategy with all nonzero circular shifts of its invested intervals over eligible returns. Each alignment pays the original total round-trip cost multiplier. ShiftRankPct gives half credit to ties. A shift can wrap a holding period around the sample boundary. These are retrospective timing diagnostics, not executable trades or statistical significance tests. No forward outcomes or rotations feed decisions.

## Dynamic position sizing

The offline sizing experiment retains the three-vote signal and compares two fixed entry/exit pairs, 55/40 and 55/35. It uses the same two archives and calendar requirements as the timing command.

```bash
python main.py sizing --db original54/history.sqlite3 --check-db new22/history.sqlite3 --start 2021-01-01 --end 2026-12-18 --export sizing-results
```

Each symbol has an independent $10,000 account with fractional shares and zero interest on cash. An entry opens the position on the following observed close. While active, the position can resize even on neutral signals. A sell closes the entire position at the next close. A final liquidation overrides pending orders. No position is short or leveraged.

| Method | Target while active |
|---|---|
| full | 100% until exit, checked against the timing engine every session |
| half | 50% at entry, then leave the units untouched until exit |
| score | 25% below 55, 50% from 55, 75% from 60 and 100% from 65 |
| volatility | 15% divided by trailing 20-session annualized close return volatility, capped at 100%. Zero volatility gives 100%. |
| capped_score | Lower of the score and volatility targets |
| entry_score | Apply the score tiers only at entry, then hold the share count until exit |
| entry_volatility | Apply the volatility rule only at entry, then hold the share count until exit |

The volatility calculation uses sample standard deviation and 252 sessions per year. The 15% setting applies to individual assets and does not guarantee a portfolio volatility. For continuously adjusted methods, a change of at least ten percentage points from the last instructed target triggers a new order. Market drift alone does not trigger an order. Targets use information available at the decision close. At the next close, the simulator solves for the instructed fraction of post-cost account value using that close as the fill price. This assumes fractional target-weight execution and is an idealization.

The full period uses costs of 0, 10 and 25 basis points per side on actual traded value. Each year is also replayed from cash at 10 basis points per side. Basket equity is the mean account value on common dates without redistributing funds. In summary.csv, return, maximum drawdown, volatility and zero-rate Sharpe use this basket. MeanWeightPct averages actual invested fractions across accounts and intervals. MeanFees is per account. Orders counts individual fills across the group. The continuous 10 bp order ledger records signed traded dollars, positive for buys, negative for sales. Terminal marks the final session.

After two full years the walk-forward analysis selects a method for each threshold pair using only the training archive and completed prior years. It ranks pooled daily basket returns by annualized Sharpe, omitting jumps between annual resets. Ties follow table order. If all ratios are undefined it defaults to full. The next year's two groups use the same choice. There is no live sizing change. Repeatedly studied dates and surviving symbols limit generalization.

## Tests

```bash
python -m pytest -q
```

The [tests](tests) exercise indicator math, scoring, filters, portfolio handling and Streamlit interactions with synthetic inputs. They do not establish live provider availability or trading performance.

## License

The original source code is licensed under the [MIT License](LICENSE). External providers retain their own data rights and usage terms.
