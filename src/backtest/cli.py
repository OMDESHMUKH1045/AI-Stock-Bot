"""Command-line history import, inventory and offline replay."""
from pathlib import Path
from datetime import date
import sqlite3

import pandas as pd
import yfinance as yf

from src.backtest.engine import MODES, run
from src.backtest.study import study
from src.backtest.regimes import run_regimes
from src.backtest.timing import run_timing
from src.backtest.sizing import run_sizing
from src.backtest.history import DEFAULT_DB, archive, catalog, load, read_csv
from src.data.demo import DemoFetcher


def history(args):
    if args.list:
        print(catalog(args.db).to_string(index=False))
        return
    if not args.ticker:
        raise ValueError("Supply --ticker or use --list.")
    ticker = args.ticker.strip().upper()
    if args.demo:
        if args.csv or args.download:
            raise ValueError("Demo mode only accepts synthetic history.")
        frame = DemoFetcher([ticker]).get_history(ticker)
        source = "synthetic"
    elif args.csv:
        frame = read_csv(args.csv)
        source = args.source or f"CSV {Path(args.csv).name}"
    elif args.download:
        if not args.start or not args.end or args.start >= args.end:
            raise ValueError("Download requires --start before --end (exclusive).")
        try:
            frame = yf.Ticker(ticker).history(start=args.start.isoformat(), end=args.end.isoformat(),
                                              interval="1d", auto_adjust=True)
        except Exception as exc:
            raise ValueError("Could not download prices. Check symbol, dates and provider.") from exc
        source = "yfinance adjusted daily"
    else:
        raise ValueError("Choose --csv, --download, or global --demo.")
    key = archive(args.db, ticker, source, frame)
    print(f"{key}  {ticker}  {len(frame)} sessions  {source}")


def replay(args):
    if args.demo:
        if args.dataset:
            raise ValueError("Omit --demo to replay an archived dataset.")
        frame = DemoFetcher(["DEMO1"]).get_history("DEMO1")
        key = "synthetic DEMO1"
    elif args.dataset:
        frame = load(args.db, args.dataset)
        key = args.dataset
    else:
        raise ValueError("Supply --dataset ID or run with --demo.")
    result = run(frame, args.mode, args.capital, args.fee_bps, args.slippage_bps,
                 args.start, args.end)
    print(f"{key} | {args.mode} | {result.curve.index[0].date()} to {result.curve.index[-1].date()}")
    print(f"Starting equity {args.capital:g} | {args.fee_bps:g} bp fees + {args.slippage_bps:g} bp slippage per fill")
    for label, value in result.metrics.items():
        shown = "N/A" if value is None else f"{value:,.3f}"
        print(f"{label:24} {shown}")
    if args.export:
        folder = Path(args.export)
        folder.mkdir(parents=True, exist_ok=False)
        result.curve.to_csv(folder / "daily.csv")
        result.trades.to_csv(folder / "trades.csv", index=False)
        pd.Series({"Dataset": key, "Mode": args.mode, "Capital": args.capital,
                   "Fee bps": args.fee_bps, "Slippage bps": args.slippage_bps,
                   **result.metrics}).to_csv(folder / "summary.csv", header=["Value"])


def dispatch(args):
    try:
        {"history": history, "backtest": replay, "study": study, "regimes": run_regimes,
         "timing": run_timing, "sizing": run_sizing}[args.command](args)
    except (OSError, sqlite3.Error) as exc:
        raise ValueError(f"Storage error: {exc}") from exc


def register(sub):
    for name, help_text in [("timing", "Compare entry and exit rules on separate archives."),
                            ("sizing", "Compare fractional position sizing on separate archives.")]:
        experiment = sub.add_parser(name, help=help_text)
        experiment.add_argument("--db", required=True)
        experiment.add_argument("--check-db", required=True)
        experiment.add_argument("--start", type=date.fromisoformat, required=True)
        experiment.add_argument("--end", type=date.fromisoformat, required=True)
        experiment.add_argument("--export", required=True)
        experiment.set_defaults(func=dispatch)
    regime = sub.add_parser("regimes", help="Compare regime rules and expanding annual selections.")
    regime.add_argument("--db", default=DEFAULT_DB)
    regime.add_argument("--start", type=date.fromisoformat, required=True)
    regime.add_argument("--end", type=date.fromisoformat, required=True)
    regime.add_argument("--export", required=True)
    regime.add_argument("--sectors", type=Path, help="CSV with Symbol,Sector for sector exclusions.")
    regime.set_defaults(func=dispatch)
    multi = sub.add_parser("study", help="Compare archived symbols across calendar and cost scenarios.")
    multi.add_argument("--db", default=DEFAULT_DB)
    multi.add_argument("--ids", nargs="+", help="Default: all snapshots, one per symbol")
    multi.add_argument("--start", type=date.fromisoformat, required=True)
    multi.add_argument("--end", type=date.fromisoformat, required=True)
    multi.add_argument("--holdout-end", type=date.fromisoformat)
    multi.add_argument("--export", required=True)
    multi.add_argument("--indicators", action="store_true", help="Run indicator attribution instead of cost and rolling tests.")
    multi.set_defaults(func=dispatch)
    hist = sub.add_parser("history", help="Archive a daily series or list snapshots.")
    source = hist.add_mutually_exclusive_group()
    source.add_argument("--csv", type=Path)
    source.add_argument("--download", action="store_true")
    source.add_argument("--list", action="store_true")
    hist.add_argument("--ticker")
    hist.add_argument("--source", help="CSV provenance label")
    test = sub.add_parser("backtest", help="Replay an immutable snapshot without network access.")
    for cmd in (hist, test):
        cmd.add_argument("--db", default=DEFAULT_DB)
        cmd.add_argument("--start", type=date.fromisoformat)
        cmd.add_argument("--end", type=date.fromisoformat)
        cmd.set_defaults(func=dispatch)
    test.add_argument("--dataset")
    test.add_argument("--mode", choices=MODES, default="technical")
    test.add_argument("--capital", type=float, default=10000.)
    test.add_argument("--fee-bps", type=float, default=5.)
    test.add_argument("--slippage-bps", type=float, default=5.)
    test.add_argument("--export", help="New output directory for daily, trade and summary CSVs")
