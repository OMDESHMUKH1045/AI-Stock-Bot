"""Entry and exit experiments on the frozen three-vote score, offline only."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.history import catalog, load
from src.backtest.regimes import periods, policies


@dataclass(frozen=True)
class Rule:
    name: str
    buy: int = 60
    sell: int = 40
    confirm: str = ""
    delay: int = 0


RULES = (Rule("control"), *(
    Rule(f"buy{buy}_sell{sell}", buy, sell)
    for buy in (55, 60, 65) for sell in (35, 40, 45) if (buy, sell) != (60, 40)
), Rule("confirm_buy", confirm="buy"), Rule("confirm_sell", confirm="sell"),
    Rule("delay5", delay=5), Rule("delay20", delay=20))


def orders(scores, rule):
    """Return signed fills at the next close. A delayed sale cannot be cancelled."""
    buy, sell = scores >= rule.buy, scores <= rule.sell
    if rule.confirm == "buy":
        buy[1:] = buy[1:] & buy[:-1]
        buy[0] = False
    if rule.confirm == "sell":
        sell[1:] = sell[1:] & sell[:-1]
        sell[0] = False
    fills = np.zeros(len(scores), dtype=np.int8)
    invested = False
    due = None
    for i in range(len(scores) - 1):
        if invested:
            if sell[i] and due is None:
                due = i + rule.delay
            if due == i or i == len(scores) - 2:
                fills[i + 1] = -1
                invested, due = False, None
        elif buy[i] and i < len(scores) - 2:
            fills[i + 1] = 1
            invested = True
    return fills


def replay(prices, fills, bps):
    """Independent interval and trade calculations, with costs on traded value."""
    c = bps / 10000
    position = fills.cumsum()
    factors = np.ones(len(prices))
    factors[1:] = np.where(position[:-1] == 1, prices[1:] / prices[:-1], 1.)
    factors[fills == 1] /= 1 + c
    factors[fills == -1] *= 1 - c
    equity = 10000 * factors.cumprod()
    trade_factors = prices[fills == -1] / prices[fills == 1] * (1 - c) / (1 + c)
    if not np.isclose(equity[-1], 10000 * trade_factors.prod(), rtol=1e-10):
        raise ValueError("Trade returns do not reconcile.")
    hold = prices[-1] / prices[1] * (1 - c) / (1 + c)
    return equity, dict(NetPct=(equity[-1] / 10000 - 1) * 100, HoldPct=(hold - 1) * 100,
                        ExposurePct=100 * position.sum() / (len(prices) - 1),
                        Trades=len(trade_factors), Wins=int((trade_factors > 1).sum()),
                        DrawdownPct=100 * (equity / np.maximum.accumulate(equity) - 1).min())


def rotation_check(prices, fills, bps):
    """Rotate exposure across eligible returns. Keep actual round-trip costs fixed."""
    exposure = fills.cumsum()[1:-1]
    moves = np.diff(np.log(prices[1:]))
    # Circular correlation computes all alignments, including the observed one at zero.
    alignment = np.fft.irfft(np.fft.rfft(moves) * np.fft.rfft(exposure).conj(), n=len(moves))
    c = bps / 10000
    log_cost = (fills == 1).sum() * (np.log1p(-c) - np.log1p(c))
    returns = np.expm1(alignment + log_cost) * 100
    other = returns[1:]
    if not len(other):
        return dict(ShiftMedianPct=np.nan, AboveShiftPP=np.nan, ShiftRankPct=np.nan)
    median = np.median(other)
    ties = np.isclose(returns[0], other, rtol=1e-10, atol=1e-9)
    rank = ((other < returns[0]) & ~ties).mean() + .5 * ties.mean()
    return dict(ShiftMedianPct=median, AboveShiftPP=returns[0] - median, ShiftRankPct=100 * rank)


def events(sample, fills):
    """Post-fill price movement is descriptive only. Exclude forced final sales."""
    close = sample.Close.to_numpy()
    for entry, exit_day in zip(np.flatnonzero(fills == 1), np.flatnonzero(fills == -1)):
        for side, i in (("buy", entry), ("sell", exit_day)):
            if i == len(close) - 1:
                continue
            row = dict(Side=side, Fill=sample.index[i].date(), Price=close[i])
            for n in (5, 20):
                row[f"Forward{n}Pct"] = (100 * (close[i+n] / close[i] - 1)
                                         if i+n < len(close) else np.nan)
            yield row


def select(results):
    """Rank fixed rules on completed training years and evaluate both sets separately."""
    annual = results.loc[results.Window == "year"]
    names = [rule.name for rule in RULES]
    train = annual[annual.Dataset == "train"]
    scores = train.groupby(["Year", "Rule"]).NetPct.mean().unstack()[names]
    folds = []
    for year in scores.index[2:]:
        prior = scores.loc[scores.index < year]
        means = prior.mean()
        winner = means.idxmax()
        for group, rows in annual[annual.Year == year].groupby("Dataset"):
            actual = rows.pivot(index="Symbol", columns="Rule", values="NetPct")
            delta = actual[winner] - actual.control
            folds.append(dict(Year=year, Dataset=group, TrainThrough=prior.index[-1],
                              Selected=winner, TrainingMean=means[winner],
                              NetPct=actual[winner].mean(), ControlPct=actual.control.mean(),
                              HoldPct=rows.HoldPct.mean(), DeltaPP=delta.mean(),
                              MedianDeltaPP=delta.median(), Improved=int((delta > 1e-9).sum()),
                              Symbols=len(delta)))
    return pd.DataFrame(folds)


def compare(panel, windows, directory):
    results, diagnostics, shifts, paths = [], [], [], {}
    for (dataset, symbol), frame in panel.items():
        for kind, start, end, bp in windows:
            sample = frame.loc[start:end]
            if (len(sample) < 3 or sample.Score.isna().any()
                    or (sample.index[0] - start).days > 7 or (end - sample.index[-1]).days > 7):
                raise ValueError(f"Insufficient coverage for {symbol} from {start} to {end}")
            close, scores = sample.Close.to_numpy(), sample.Score.to_numpy()
            tag = dict(Dataset=dataset, Symbol=symbol)
            for rule in RULES:
                fills = orders(scores, rule)
                equity, metrics = replay(close, fills, bp)
                results.append(dict(**tag, Window=kind, Year=start.year, Start=start.date(),
                                    End=end.date(), Bps=bp, Rule=rule.name, **metrics))
                if kind == "baseline":
                    shifts.append(dict(**tag, Rule=rule.name, NetPct=metrics["NetPct"],
                                       **rotation_check(close, fills, bp)))
                    curves = paths.setdefault((dataset, rule.name), [])
                    curves.append(pd.Series(equity, index=sample.index))
                    if rule.name == "control":
                        diagnostics.extend(dict(**tag, **event) for event in events(sample, fills))
    basket = []
    for (dataset, name), paths_for_rule in paths.items():
        if len({(d.index[0], d.index[-1]) for d in paths_for_rule}) != 1:
            raise ValueError("Basket endpoints must agree.")
        level = pd.concat(paths_for_rule, axis=1, join="inner").mean(axis=1)
        basket.append(pd.DataFrame(dict(Date=level.index, Dataset=dataset, Rule=name,
                                        Equity=level, DrawdownPct=100 * (level / level.cummax() - 1))))
    results = pd.DataFrame(results)
    keys = ["Dataset", "Window", "Start", "End", "Bps"]
    control = results[results.Rule == "control"][[*keys, "Symbol", "NetPct"]]
    results = results.merge(control.rename(columns={"NetPct": "ControlPct"}),
                            on=[*keys, "Symbol"], validate="many_to_one")
    results["DeltaPP"] = results.NetPct - results.ControlPct
    results["Better"] = results.DeltaPP > 1e-9
    summary = results.groupby([*keys, "Rule"], as_index=False).agg(
        NetPct=("NetPct", "mean"), HoldPct=("HoldPct", "mean"), MedianPct=("NetPct", "median"),
        DeltaPP=("DeltaPP", "mean"), Improved=("Better", "sum"), Trades=("Trades", "sum"),
        ExposurePct=("ExposurePct", "mean"))
    event_columns = ["Dataset", "Symbol", "Side", "Fill", "Price", "Forward5Pct", "Forward20Pct"]
    folds = select(results)
    directory.mkdir(parents=True)
    for name, table in [("results", results), ("summary", summary), ("walk_forward", folds),
                        ("basket", pd.concat(basket)), ("rotations", pd.DataFrame(shifts)),
                        ("events", pd.DataFrame(diagnostics, columns=event_columns))]:
        table.to_csv(directory / f"{name}.csv", index=False)
    print(folds.round(2).to_string(index=False))


def study_inputs(args):
    directory = Path(args.export)
    if args.demo or directory.exists():
        raise ValueError("Use archived data without --demo and a new export directory.")
    windows = list(periods(args.start, args.end))
    listing = pd.concat([catalog(db).assign(Dataset=group)
                         for group, db in [("train", args.db), ("check", args.check_db)]])
    if listing.Dataset.nunique() != 2 or listing.symbol.duplicated().any():
        raise ValueError("Supply two nonempty archives with distinct symbols, one snapshot each.")
    panel = {}
    for row in listing.sort_values("symbol").itertuples():
        db = args.db if row.Dataset == "train" else args.check_db
        panel[row.Dataset, row.symbol] = policies(load(db, row.id))[1]["no_trend"]
    return directory, windows, listing, panel


def run_timing(args):
    directory, windows, listing, panel = study_inputs(args)
    compare(panel, windows, directory)
    listing.to_csv(directory / "datasets.csv", index=False)
