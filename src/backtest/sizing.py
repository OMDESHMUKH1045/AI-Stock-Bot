"""Offline fractional positions. Decisions at close, fills at the following close."""
import numpy as np
import pandas as pd

from src.backtest.timing import Rule, orders, replay, study_inputs

METHODS = ("full", "half", "score", "volatility", "capped_score",
           "entry_score", "entry_volatility")
RULES = (Rule("55/40", 55, 40), Rule("55/35", 55, 35))


def targets(scores, volatility, fills, method):
    """Align target changes with fills. NaN means leave units untouched."""
    if method not in METHODS or not np.isfinite(volatility).all() or np.any(volatility < 0):
        raise ValueError("Invalid sizing method or trailing volatility.")
    tiers = np.select([scores >= 65, scores >= 60, scores >= 55], [1., .75, .5], .25)
    cap = .15 / np.maximum(volatility, .15)
    desired = {"full": np.ones(len(scores)), "half": np.full(len(scores), .5),
               "score": tiers, "volatility": cap, "capped_score": np.minimum(tiers, cap)}[method.removeprefix("entry_")]
    if method.startswith("entry_"):
        # Size from the signal close once. Exit and end-of-window liquidation still apply.
        result = np.full(len(scores), np.nan)
        result[1:] = np.where(fills[1:] > 0, desired[:-1], np.where(fills[1:] < 0, 0., np.nan))
        return result
    active = fills.cumsum()
    instructions = np.full(len(scores), np.nan)
    previous = 0.
    for i in range(1, len(scores)):
        weight = desired[i-1] if active[i] else 0.
        if fills[i] or abs(weight - previous) >= .10:
            instructions[i] = weight
            previous = weight
    return instructions


def account(prices, instructions, bps):
    """Solve for a fraction of post-fee equity without borrowing on buys."""
    if (not 0 <= bps < 10000 or len(prices) != len(instructions) or len(prices) < 3
            or not np.isfinite(prices).all() or np.any(prices <= 0)
            or np.any((instructions < 0) | (instructions > 1))):
        raise ValueError("Invalid prices, costs or target weights.")
    cost = bps / 10000
    equity = np.empty(len(prices))
    invested = np.empty(len(prices))
    units = np.zeros(len(prices))
    trades = np.zeros(len(prices))
    cash, shares = 10000., 0.
    for i, (price, target) in enumerate(zip(prices, instructions)):
        value = shares * price
        if not np.isnan(target):
            gap = target * (cash + value) - value
            amount = gap / (1 + np.sign(gap) * target * cost)
            cash -= amount + abs(amount) * cost
            shares = 0. if target == 0 else shares + amount / price
            trades[i] = amount
        units[i] = shares
        invested[i] = shares * price
        equity[i] = cash + invested[i]
    fees = np.abs(trades) * cost
    rebuilt = 10000 + np.r_[0., np.cumsum(units[:-1] * np.diff(prices))] - fees.cumsum()
    if (np.any(invested < -1e-7) or np.any(equity < invested - 1e-7)
            or not np.allclose(equity, rebuilt, rtol=1e-9) or shares != 0):
        raise ValueError("Unfunded position, reconciliation failure or missing liquidation.")
    return equity, invested / equity, trades, fees


def statistics(equity):
    changes = np.diff(equity) / equity[:-1]
    sigma = changes.std(ddof=1)
    return dict(NetPct=100 * (equity[-1] / 10000 - 1),
                MaxDD=100 * (equity / np.maximum.accumulate(equity) - 1).min(),
                VolPct=100 * np.sqrt(252) * sigma,
                Sharpe=np.sqrt(252) * changes.mean() / sigma if sigma > 1e-12 else np.nan)


def select(curves):
    """Use prior training years only. Pool within-year returns without artificial reset moves."""
    records = []
    for rule in RULES:
        train = curves.query("Dataset == 'train' and Rule == @rule.name and Window == 'year'")
        grid = train.pivot(index="Date", columns="Method", values="Equity")[list(METHODS)]
        changes = grid.groupby(grid.index.year).pct_change(fill_method=None)
        for year in sorted(grid.index.year.unique())[2:]:
            prior = changes[changes.index.year < year]
            ranking = np.sqrt(252) * prior.mean() / prior.std().replace(0, np.nan)
            best = ranking.idxmax() if ranking.notna().any() else "full"
            records.append(dict(Rule=rule.name, Year=year, TrainThrough=year-1,
                                Selected=best, TrainingSharpe=ranking[best]))
    return pd.DataFrame(records)


def compare(panel, windows, directory):
    records, ledger, baskets = [], [], []
    for group in ("train", "check"):
        source = {symbol: df.assign(Vol=df.Close.pct_change(fill_method=None).rolling(20).std()
                                     * np.sqrt(252))
                  for (dataset, symbol), df in panel.items() if dataset == group}
        for kind, start, end, bp in windows:
            curves = {}
            label = dict(Dataset=group, Window=kind, Year=start.year, Start=start.date(),
                         End=end.date(), Bps=bp)
            for symbol, data in source.items():
                sample = data.loc[start:end]
                if (len(sample) < 3 or sample.Score.isna().any()
                        or (sample.index[0] - start).days > 7 or (end - sample.index[-1]).days > 7):
                    raise ValueError(f"Insufficient coverage for {symbol} at {start.date()}")
                prices = sample.Close.to_numpy()
                scores = sample.Score.to_numpy()
                for rule in RULES:
                    fills = orders(scores, rule)
                    reference, control = replay(prices, fills, bp)
                    for method in METHODS:
                        target = targets(scores, sample.Vol.to_numpy(), fills, method)
                        equity, weights, trades, fees = account(prices, target, bp)
                        if method == "full" and not np.allclose(equity, reference, rtol=1e-9):
                            raise ValueError("Full allocation diverged from the timing engine.")
                        tag = dict(**label, Rule=rule.name, Method=method)
                        curves.setdefault((rule.name, method), []).append(pd.Series(equity, index=sample.index))
                        actions = np.flatnonzero(np.abs(trades) > 1e-8)
                        records.append(dict(**tag, Symbol=symbol, **statistics(equity),
                                            HoldPct=control["HoldPct"], ControlPct=control["NetPct"],
                                            MeanWeightPct=100 * weights[:-1].mean(), Fees=fees.sum(),
                                            Orders=len(actions), TradedValue=np.abs(trades).sum()))
                        if kind == "baseline":
                            for i in actions:
                                ledger.append(dict(Dataset=group, Symbol=symbol, Rule=rule.name,
                                                   Method=method, Decision=sample.index[i-1].date(),
                                                   Fill=sample.index[i].date(), Price=prices[i],
                                                   Target=target[i], SignedValue=trades[i],
                                                   Fee=fees[i], Equity=equity[i],
                                                   Terminal=i == len(prices)-1))
            for (rule, method), series in curves.items():
                if len({(s.index[0], s.index[-1]) for s in series}) != 1:
                    raise ValueError("Mismatched basket endpoints.")
                value = pd.concat(series, axis=1, join="inner").mean(axis=1)
                baskets.append(pd.DataFrame(dict(**label, Rule=rule, Method=method,
                                                 Date=value.index, Equity=value.to_numpy())))
    results = pd.DataFrame(records)
    results["BeatFull"] = results.NetPct > results.ControlPct + 1e-9
    curves = pd.concat(baskets, ignore_index=True)
    keys = ["Dataset", "Window", "Year", "Start", "End", "Bps", "Rule", "Method"]
    risk = pd.DataFrame([{**dict(zip(keys, key)), **statistics(d.Equity.to_numpy())}
                         for key, d in curves.groupby(keys)])
    summary = results.groupby(keys, as_index=False).agg(
        Symbols=("Symbol", "size"), HoldPct=("HoldPct", "mean"), BeatFull=("BeatFull", "sum"),
        MeanWeightPct=("MeanWeightPct", "mean"), Orders=("Orders", "sum"), MeanFees=("Fees", "mean"))
    summary = summary.merge(risk, on=keys, validate="one_to_one")
    folds = select(curves)
    annual = summary[summary.Window == "year"]
    chosen = annual.merge(folds, on=["Rule", "Year"])
    chosen = chosen[chosen.Method == chosen.Selected].merge(
        annual.loc[annual.Method == "full", ["Dataset", "Rule", "Year", "NetPct", "MaxDD"]],
        on=["Dataset", "Rule", "Year"], suffixes=("", "Full"), validate="one_to_one")
    directory.mkdir(parents=True)
    ledger_columns = ["Dataset", "Symbol", "Rule", "Method", "Decision", "Fill", "Price",
                      "Target", "SignedValue", "Fee", "Equity", "Terminal"]
    for name, frame in [("summary", summary), ("results", results), ("basket", curves),
                        ("orders", pd.DataFrame(ledger, columns=ledger_columns)), ("walk_forward", chosen)]:
        frame.to_csv(directory / f"{name}.csv", index=False)
    print(summary[summary.Window == "baseline"].round(2).to_string(index=False))


def run_sizing(args):
    directory, windows, listing, panel = study_inputs(args)
    compare(panel, windows, directory)
    listing.to_csv(directory / "datasets.csv", index=False)
