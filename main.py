#!/usr/bin/env python3
"""
AI-Stock-Bot – Command-line interface.

Usage examples:
    # Analyse a list of tickers for long-term investing
    python main.py analyse --tickers AAPL MSFT GOOGL --scenario long_term

    # Screen the default universe for value stocks
    python main.py screen --max-pe 25 --min-revenue-growth 0.10

    # Show portfolio snapshot
    python main.py portfolio --holdings AAPL:10 MSFT:5 TSLA:3

    # Show detailed report for a single stock
    python main.py report --ticker AAPL --scenario short_term
"""

from __future__ import annotations

import argparse
import sys

import config
from src.data.fetcher import StockDataFetcher
from src.models.portfolio import Portfolio
from src.models.recommender import analyse_stock, build_summary_row, rank_stocks
from src.models.screener import StockScreener
from src.utils.helpers import get_logger, print_table, signal_emoji

logger = get_logger("ai_stock_bot.cli")

SCENARIOS = list(config.SCENARIO_WEIGHTS.keys())


# ---------------------------------------------------------------------------
# Sub-command handlers
# ---------------------------------------------------------------------------

def cmd_analyse(args: argparse.Namespace) -> None:
    tickers = args.tickers or config.DEFAULT_TICKERS.split(",")
    fetcher = StockDataFetcher(tickers)

    print(f"\n📊  Analysing {len(tickers)} ticker(s) — scenario: {args.scenario}\n")
    results = rank_stocks(tickers, fetcher, scenario=args.scenario, top_n=args.top)

    rows = [build_summary_row(r) for r in results]
    print_table(rows, title=f"Stock Rankings — {args.scenario.replace('_', ' ').title()}")

    if args.verbose:
        for r in results:
            _print_detail(r)


def cmd_report(args: argparse.Namespace) -> None:
    ticker = args.ticker.upper()
    fetcher = StockDataFetcher([ticker])

    print(f"\n📈  Full report for {ticker} — scenario: {args.scenario}\n")
    result = analyse_stock(ticker, fetcher, scenario=args.scenario)
    _print_detail(result)


def cmd_screen(args: argparse.Namespace) -> None:
    tickers = args.tickers or config.DEFAULT_TICKERS.split(",")
    fetcher = StockDataFetcher(tickers)
    screener = StockScreener(fetcher)

    print(f"\n🔍  Screening {len(tickers)} ticker(s) …\n")
    passed = screener.screen(
        tickers=tickers,
        max_pe=args.max_pe,
        min_pe=args.min_pe,
        max_peg=args.max_peg,
        min_revenue_growth=args.min_revenue_growth,
        max_debt_to_equity=args.max_debt_to_equity,
        min_current_ratio=args.min_current_ratio,
        min_roe=args.min_roe,
        min_rsi=args.min_rsi,
        max_rsi=args.max_rsi,
        require_sma_bullish=args.sma_bullish,
        require_macd_bullish=args.macd_bullish,
    )

    if not passed:
        print("No stocks passed the screening criteria.")
        return

    rows = [
        {
            "Ticker": p["ticker"],
            "P/E": p["fundamentals"].get("pe_ratio", "-"),
            "PEG": p["fundamentals"].get("peg_ratio", "-"),
            "Rev Growth": p["fundamentals"].get("revenue_growth", "-"),
            "D/E": p["fundamentals"].get("debt_to_equity", "-"),
            "ROE": p["fundamentals"].get("return_on_equity", "-"),
            "Sector": p["fundamentals"].get("sector", "-"),
        }
        for p in passed
    ]
    print_table(rows, title="Screener Results")


def cmd_portfolio(args: argparse.Namespace) -> None:
    holdings: dict[str, float] = {}
    for item in args.holdings:
        try:
            ticker, qty = item.split(":")
            holdings[ticker.upper()] = float(qty)
        except ValueError:
            logger.error("Invalid holding format '%s'. Use TICKER:QTY", item)
            sys.exit(1)

    fetcher = StockDataFetcher(list(holdings.keys()))
    portfolio = Portfolio(holdings)

    print("\n💼  Portfolio Snapshot\n")
    portfolio.print_snapshot(fetcher)

    if args.scenario:
        print(f"\nRunning {args.scenario} analysis on portfolio holdings …")
        results = rank_stocks(
            list(holdings.keys()), fetcher, scenario=args.scenario
        )
        rows = [build_summary_row(r) for r in results]
        print_table(rows, title=f"Portfolio Analysis — {args.scenario}")


# ---------------------------------------------------------------------------
# Detail printer
# ---------------------------------------------------------------------------

def _print_detail(result: dict) -> None:
    ticker = result.get("ticker", "?")
    scenario = result.get("scenario", "?")
    score = result.get("composite_score", 0)
    signal = signal_emoji(result.get("signal", "HOLD"))

    print(f"{'─' * 60}")
    print(f"  {ticker}  |  {scenario.replace('_',' ').title()}  |  Score: {score:.1f}  |  {signal}")
    print(f"{'─' * 60}")

    tech = result.get("technical", {})
    fund = result.get("fundamental", {})
    sent = result.get("sentiment", {})
    fd = result.get("fundamentals_data", {})

    print("\n  📉 Technical Analysis")
    print(f"     Score  : {tech.get('score', '-')}")
    print(f"     Price  : {tech.get('latest_price', '-')}")
    print(f"     RSI    : {tech.get('rsi', '-')}  → {tech.get('rsi_signal', '-')}")
    print(f"     MACD   : {tech.get('macd_signal', '-')}")
    print(f"     Trend  : {tech.get('trend_signal', '-')}")
    print(f"     BB     : {tech.get('bb_signal', '-')}")

    print("\n  📊 Fundamental Analysis")
    print(f"     Score          : {fund.get('score', '-')}")
    print(f"     Company        : {fd.get('company_name', '-')}")
    print(f"     Sector         : {fd.get('sector', '-')}")
    print(f"     P/E            : {fd.get('pe_ratio', '-')}")
    print(f"     PEG            : {fd.get('peg_ratio', '-')}")
    print(f"     Revenue Growth : {fd.get('revenue_growth', '-')}")
    print(f"     D/E Ratio      : {fd.get('debt_to_equity', '-')}")
    print(f"     ROE            : {fd.get('return_on_equity', '-')}")
    print(f"     Valuation      : {fund.get('valuation_signal', '-')}")
    print(f"     Growth         : {fund.get('growth_signal', '-')}")
    print(f"     Health         : {fund.get('health_signal', '-')}")

    print("\n  📰 Sentiment Analysis")
    print(f"     Score      : {sent.get('score', '-')}")
    print(f"     Signal     : {sent.get('signal', '-')}")
    print(f"     Polarity   : {sent.get('polarity', '-')}")
    print(f"     Headlines  : {sent.get('headline_count', 0)}")
    for h in sent.get("headlines", [])[:3]:
        print(f"       • {h[:90]}")
    print()


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-stock-bot",
        description="AI-powered stock market analysis and recommendation tool.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- analyse -------------------------------------------------------------
    p_analyse = sub.add_parser("analyse", help="Rank and recommend stocks.")
    p_analyse.add_argument("--tickers", nargs="+", help="Tickers to analyse (default: config)")
    p_analyse.add_argument("--scenario", choices=SCENARIOS, default="long_term")
    p_analyse.add_argument("--top", type=int, default=None, help="Show only top N results")
    p_analyse.add_argument("--verbose", "-v", action="store_true")
    p_analyse.set_defaults(func=cmd_analyse)

    # --- report --------------------------------------------------------------
    p_report = sub.add_parser("report", help="Detailed report for a single stock.")
    p_report.add_argument("--ticker", required=True)
    p_report.add_argument("--scenario", choices=SCENARIOS, default="long_term")
    p_report.set_defaults(func=cmd_report)

    # --- screen --------------------------------------------------------------
    p_screen = sub.add_parser("screen", help="Screen stocks by criteria.")
    p_screen.add_argument("--tickers", nargs="+")
    p_screen.add_argument("--max-pe", type=float)
    p_screen.add_argument("--min-pe", type=float)
    p_screen.add_argument("--max-peg", type=float)
    p_screen.add_argument("--min-revenue-growth", type=float)
    p_screen.add_argument("--max-debt-to-equity", type=float)
    p_screen.add_argument("--min-current-ratio", type=float)
    p_screen.add_argument("--min-roe", type=float)
    p_screen.add_argument("--min-rsi", type=float)
    p_screen.add_argument("--max-rsi", type=float)
    p_screen.add_argument("--sma-bullish", action="store_true")
    p_screen.add_argument("--macd-bullish", action="store_true")
    p_screen.set_defaults(func=cmd_screen)

    # --- portfolio -----------------------------------------------------------
    p_port = sub.add_parser("portfolio", help="Track and analyse a portfolio.")
    p_port.add_argument("--holdings", nargs="+", required=True,
                        metavar="TICKER:QTY",
                        help="Holdings as TICKER:QTY pairs, e.g. AAPL:10")
    p_port.add_argument("--scenario", choices=SCENARIOS, default=None)
    p_port.set_defaults(func=cmd_portfolio)

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
