"""Fixed-rule, multi-asset technical backtests. No live requests or tuning."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.engine import signals, simulate
from src.backtest.history import catalog, load


def windows(start, end, holdout=None):
    """Full period, annual resets, quarterly-start one-year windows and cost stresses."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start.month != 1 or start.day != 1 or end.month != 12 or end.day != 31 or start >= end:
        raise ValueError("Use whole calendar years from January 1 to December 31.")
    yield "baseline", start, end, 10
    for cost in (0, 25):
        yield "cost", start, end, cost
    for day in pd.date_range(start, end, freq="QS"):
        stop = day + pd.DateOffset(years=1) - pd.Timedelta(days=1)
        if stop <= end:
            yield "year" if day.month == 1 else "offset", day, stop, 10
    if holdout:
        if pd.Timestamp(holdout) <= end:
            raise ValueError("Holdout end must follow the baseline.")
        yield "holdout", end + pd.Timedelta(days=1), pd.Timestamp(holdout), 10


def reconcile(report):
    """Independently reconstruct the daily equity path from signal transitions."""
    d = report.curve
    if not np.isclose(d.Equity.iloc[-1] - d.Equity.iloc[0], report.trades.NetPnL.sum()):
        raise ValueError("Trade ledger does not reconcile.")
    position = d.Signal.map({"BUY": 1., "SELL": 0.}).ffill().shift().fillna(0)
    position.iloc[-1] = 0
    change = position.diff().fillna(0)
    factor = 1 + d.Close.pct_change().fillna(0) * position.shift().fillna(0)
    return factor, change


def evaluate(panel, periods):
    """Replay each window independently. Earlier bars only warm the indicators."""
    records, trades, curves = [], [], {}
    for symbol, frame in panel.items():
        for kind, start, end, bp in periods:
            sample = frame.loc[start:end]
            if (len(sample) < 3 or sample.Signal.eq("WARMUP").any()
                    or (sample.index[0] - start).days > 7 or (end - sample.index[-1]).days > 7):
                raise ValueError(f"Insufficient coverage for {symbol} from {start.date()} to {end.date()}")
            r = simulate(sample, 10000., bp / 2, bp / 2)
            d = r.curve
            factor, change = reconcile(r)
            factor[change > 0] /= 1 + bp / 10000
            factor[change < 0] *= 1 - bp / 10000
            if not np.allclose(10000 * factor.cumprod(), d.Equity, rtol=1e-9):
                raise ValueError(f"Equity mismatch for {symbol}")
            label = dict(Symbol=symbol, Window=kind, Start=start.date(), End=end.date(), Bps=bp)
            records.append({**label, "First": d.index[0].date(), "Last": d.index[-1].date(),
                            "Sessions": len(d), **r.metrics,
                            "Hold drawdown %": 100 * (d.BuyHold / d.BuyHold.cummax() - 1).min(),
                            "Hold volatility %": d.BuyHold.pct_change().std() * np.sqrt(252) * 100})
            if kind in ("baseline", "holdout"):
                curves[kind, symbol] = d[["Equity", "BuyHold"]]
                if not r.trades.empty:
                    trades.append(r.trades.assign(**label))
    results = pd.DataFrame(records)
    results["Outperformed"] = results["Excess (pp)"] > 0
    ledger = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame(columns=["Symbol", "Window"])
    basket = []
    for kind in ("baseline", "holdout"):
        series = [v for (k, _), v in curves.items() if k == kind]
        if not series:
            continue
        # Restrict basket marks to shared dates. Never fill absent market quotes.
        if len({(s.index[0], s.index[-1]) for s in series}) != 1:
            raise ValueError("Basket start and end sessions must match across symbols.")
        both = pd.concat(series, axis=1, join="inner")
        marks = pd.DataFrame({key: both[key].mean(axis=1) if len(series) > 1 else both[key]
                              for key in ("Equity", "BuyHold")})
        basket.append(marks.assign(Window=kind))
    return results, ledger, pd.concat(basket)


def study(args):
    if args.demo:
        raise ValueError("Use archived dataset IDs without --demo.")
    directory = Path(args.export)
    if directory.exists():
        raise ValueError("Choose a new export directory.")
    periods = list(windows(args.start, args.end, args.holdout_end))
    listing = catalog(args.db)
    chosen = listing if not args.ids else listing[listing.id.isin(args.ids)]
    if chosen.empty or (args.ids and set(chosen.id) != set(args.ids)):
        raise ValueError("Unknown or empty dataset selection.")
    if chosen.symbol.duplicated().any():
        raise ValueError("Select exactly one snapshot per symbol with --ids.")
    if getattr(args, "indicators", False):
        from src.backtest.attribution import analyze
        return analyze(args.db, chosen, periods, directory)
    panel = {}
    for row in chosen.sort_values("symbol").itertuples():
        frame = load(args.db, row.id)
        panel[row.symbol] = frame[["Close"]].join(signals(frame, "technical"))
    results, ledger, basket = evaluate(panel, periods)
    calendar = pd.DatetimeIndex(sorted(set().union(*(f.index for f in panel.values()))))
    gaps = [(name, dt.date()) for name, f in panel.items() for dt in calendar.difference(f.index)]
    directory.mkdir(parents=True)
    pd.DataFrame(gaps, columns=["Symbol", "AbsentDate"]).to_csv(directory / "gaps.csv", index=False)
    chosen.to_csv(directory / "datasets.csv", index=False)
    results.to_csv(directory / "results.csv", index=False)
    ledger.to_csv(directory / "trades.csv", index=False)
    basket.to_csv(directory / "basket.csv")
    summary = results.groupby(["Window", "Start", "End", "Bps"], as_index=False).agg(
        Symbols=("Symbol", "size"), BeatHold=("Outperformed", "sum"),
        MeanBot=("Net return %", "mean"), MeanHold=("Buy and hold %", "mean"),
        MedianExcess=("Excess (pp)", "median"), Trades=("Round trips", "sum"))
    summary.to_csv(directory / "summary.csv", index=False)
    print(summary.round(2).to_string(index=False))
