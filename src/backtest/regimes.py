"""Offline, per-asset market states and expanding annual policy selection."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.attribution import components, decisions
from src.backtest.history import catalog, load
from src.backtest.regime_report import write_report
from src.backtest.robustness import basket_risk, exclusions
from src.backtest.study import evaluate

POLICIES = ("full", "no_trend", "regime", "sma50", "hold")


def classify(close):
    """Classify after today's close using trailing returns only. Stress takes priority."""
    log_price = np.log(close)
    move = log_price.diff()
    short = move.rolling(20).std()
    long = move.rolling(63).std()
    distance = log_price.diff(63)
    band = .75 * long * np.sqrt(63)
    state = np.select(
        [long.isna(), (long > 0) & (short >= 1.5 * long), distance > band, distance < -band],
        ["warmup", "stress", "bull", "bear"], default="range")
    return pd.Series(state, index=close.index, name="State")


def policies(frame):
    data = components(frame)
    close = data.Close
    state = classify(close)
    no_trend = (50 + 50 * (data[["rsi", "macd", "bb"]].sum(axis=1, min_count=3) / 3))
    no_trend = no_trend.map(lambda x: round(float(x), 2))
    regime = state.map({"bull": 100., "bear": 0., "stress": 0.})
    regime = regime.where(state != "range", no_trend)
    sma = close.rolling(50).mean()
    scores = {"full": data.full, "no_trend": no_trend, "regime": regime,
              "sma50": (close > sma).astype(float) * 100, "hold": pd.Series(100., index=close.index)}
    # All competitors use the same readiness dates, including the passive reference.
    ready = state.ne("warmup") & data.full.notna()
    return state, {name: decisions(close, score.where(ready)) for name, score in scores.items()}


def periods(start, end):
    first, last = pd.Timestamp(start), pd.Timestamp(end)
    if first.day != 1 or first.month != 1 or last.year < first.year + 2:
        raise ValueError("Start on January 1 and allow two full training years plus a test period.")
    yield "baseline", first, last, 10
    for bp in (0, 25):
        yield "cost", first, last, bp
    for year in range(first.year, last.year + 1):
        yield "year", pd.Timestamp(year, 1, 1), min(last, pd.Timestamp(year, 12, 31)), 10


def walk_forward(results):
    """Pick the best historical mean across completed yearly resets. Ties follow POLICIES."""
    annual = results.loc[results.Window.eq("year")].copy()
    annual["Year"] = pd.to_datetime(annual.Start).dt.year
    scores = annual.groupby(["Year", "Policy"])["Net return %"].mean().unstack()[list(POLICIES)]
    if scores.isna().any().any():
        raise ValueError("Missing annual policy scores.")
    records = []
    for year in scores.index[2:]:
        training = scores.loc[scores.index < year]
        means = training.mean()
        winner = means.idxmax()
        actual = scores.loc[year]
        records.append(dict(Year=year, TrainThrough=training.index[-1], Selected=winner,
                            TrainingMean=means[winner], Realized=actual[winner],
                            Full=actual.full, Hold=actual.hold,
                            **{f"Train_{k}": means[k] for k in POLICIES}))
    return pd.DataFrame(records)


def summarize(results):
    """Compare to a passive investment sized to the realized fraction of eligible intervals."""
    # Exposure in the engine divides by N-1 intervals. The first fill is at close 2.
    fraction = results["Exposure %"] / 100 * (results.Sessions - 1) / (results.Sessions - 2)
    results["MatchedPassive"] = fraction * results["Buy and hold %"]
    results["TimingPP"] = results["Net return %"] - results.MatchedPassive
    return results.groupby(["Window", "Start", "End", "Bps", "Policy"], as_index=False).agg(
        Symbols=("Symbol", "size"), MeanReturn=("Net return %", "mean"),
        MedianReturn=("Net return %", "median"), MeanHold=("Buy and hold %", "mean"),
        BeatHold=("Outperformed", "sum"), Exposure=("Exposure %", "mean"),
        Trades=("Round trips", "sum"), MatchedPassive=("MatchedPassive", "mean"),
        TimingPP=("TimingPP", "mean"))


def run_regimes(args):
    directory = Path(args.export)
    if args.demo or directory.exists():
        raise ValueError("Use an archive without --demo and a new export directory.")
    windows = list(periods(args.start, args.end))
    listing = catalog(args.db).sort_values("symbol")
    if listing.empty or listing.symbol.duplicated().any():
        raise ValueError("Use an archive with exactly one snapshot per symbol.")
    panels = {key: {} for key in POLICIES}
    daily = []
    for row in listing.itertuples():
        state, strategies = policies(load(args.db, row.id))
        for key, panel in panels.items():
            panel[row.symbol] = strategies[key]
        detail = strategies["regime"].assign(Symbol=row.symbol, State=state)
        daily.append(detail.loc[windows[0][1]:windows[0][2]])
    records, baskets, trades = [], [], []
    for key, panel in panels.items():
        result, ledger, basket = evaluate(panel, windows)
        if key == "hold" and not np.allclose(result["Excess (pp)"], 0, atol=1e-8):
            raise ValueError("Passive control differs from buy and hold.")
        records.extend(result.assign(Policy=key).to_dict("records"))
        baskets.append(basket.assign(Policy=key))
        if not ledger.empty:
            trades.append(ledger.assign(Policy=key))
    results = pd.DataFrame(records)
    results["Outperformed"] = results["Excess (pp)"] > 1e-9
    summary = summarize(results)
    folds = walk_forward(results)
    basket = pd.concat(baskets).reset_index()
    states = pd.concat(daily).reset_index()
    union = pd.DatetimeIndex(states.Date.unique()).sort_values()
    gaps = [(s, d.date()) for s, group in states.groupby("Symbol")
            for d in union.difference(group.Date)]
    sensitivity = exclusions(results, getattr(args, "sectors", None))
    risk = basket_risk(basket)
    directory.mkdir(parents=True)
    for name, table in [("sensitivity", sensitivity), ("risk", risk),
                        ("datasets", listing), ("summary", summary), ("results", results),
                        ("basket", basket), ("states", states), ("walk_forward", folds),
                        ("gaps", pd.DataFrame(gaps, columns=["Symbol", "AbsentDate"])),
                        ("trades", pd.concat(trades, ignore_index=True))]:
        table.to_csv(directory / f"{name}.csv", index=False)
    write_report(directory)
    print(summary[summary.Window == "baseline"].round(2).to_string(index=False))
    print(folds.round(2).to_string(index=False))
