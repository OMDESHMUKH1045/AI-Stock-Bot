"""Offline indicator diagnostics. No fitting or changes to production settings."""
import numpy as np
import pandas as pd

import config
from src.analysis.technical import add_all_indicators, score_indicator_window
from src.backtest.history import load
from src.backtest.study import evaluate

KEYS = ("rsi", "macd", "bb", "trend")


def components(frame):
    bars = add_all_indicators(frame[["Close"]])
    rows = []
    for i in range(len(bars)):
        result = score_indicator_window(bars.iloc[max(0, i-20):i+1], raw_components=True)
        rows.append({} if result is None else dict(full=result["score"], **result["components"]))
    return frame[["Close"]].join(pd.DataFrame(rows, index=frame.index, columns=["full", *KEYS]))


def variants(data):
    """Keep other votes fixed for removal, then test sensitivity to rescaling."""
    yield "full", data.full
    for key in KEYS:
        remaining = data[[k for k in KEYS if k != key]].sum(axis=1, min_count=3)
        for name, vote in (("only", data[key]), ("without", remaining / 4),
                           ("rescaled_without", remaining / 3)):
            score = (50 + 50 * vote).map(lambda x: round(float(x), 2))
            yield f"{name}_{key}", score


def decisions(close, score):
    signal = np.select([score.isna(), score >= config.BUY_SCORE_THRESHOLD,
                        score <= config.SELL_SCORE_THRESHOLD], ["WARMUP", "BUY", "SELL"], "HOLD")
    return pd.DataFrame(dict(Close=close, Score=score, Signal=signal))


def forward(sample, horizon):
    """Rank correlation with returns from the next close. Never cross window ends."""
    entry = sample.Close.shift(-1)
    target = entry.shift(-horizon) / entry - 1
    for key in ("full", *KEYS):
        pair = pd.DataFrame(dict(vote=sample[key], target=target)).dropna()
        rank = pair.rank()
        ic = rank.vote.corr(rank.target) if len(pair) >= 3 and rank.nunique().min() > 1 else np.nan
        yield dict(Indicator=key, Horizon=horizon, Pairs=len(pair), Spearman=ic)


def analyze(db, chosen, periods, directory):
    periods = [p for p in periods if p[0] in ("baseline", "holdout", "year")]
    panels, correlations = {}, []
    for row in chosen.sort_values("symbol").itertuples():
        data = components(load(db, row.id))
        for name, score in variants(data):
            panels.setdefault(name, {})[row.symbol] = decisions(data.Close, score)
        for kind, start, end, _ in periods:
            for horizon in (5, 20):
                for record in forward(data.loc[start:end], horizon):
                    correlations.append(dict(Symbol=row.symbol, Window=kind, Start=start.date(),
                                             End=end.date(), **record))
    records, curves = [], []
    for name, panel in panels.items():
        result, _, basket = evaluate(panel, periods)
        records.extend(result.assign(Variant=name).to_dict("records"))
        curves.append(basket.assign(Variant=name))
    results = pd.DataFrame.from_records(records)
    keys = ["Window", "Start", "End"]
    baseline = results.loc[results.Variant == "full", [*keys, "Symbol", "Net return %"]]
    results = results.merge(baseline.rename(columns={"Net return %": "FullReturn"}),
                            on=[*keys, "Symbol"], validate="many_to_one")
    results["DeltaPP"] = results["Net return %"] - results.FullReturn
    results["Better"] = results.DeltaPP > 1e-9
    summary = results.groupby([*keys, "Variant"], as_index=False).agg(
        MeanReturn=("Net return %", "mean"), MeanHold=("Buy and hold %", "mean"),
        MeanDelta=("DeltaPP", "mean"), MedianDelta=("DeltaPP", "median"),
        BeatFull=("Better", "sum"), BeatHold=("Outperformed", "sum"),
        Exposure=("Exposure %", "mean"), Trades=("Round trips", "sum"))
    directory.mkdir(parents=True)
    for name, table in [("datasets", chosen), ("results", results), ("summary", summary),
                        ("correlations", pd.DataFrame(correlations))]:
        table.to_csv(directory / f"{name}.csv", index=False)
    pd.concat(curves).to_csv(directory / "basket.csv")
    print(summary[summary.Window != "year"].round(3).to_string(index=False))
