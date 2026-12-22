"""Single-symbol long/cash replay with close decisions and next-close fills."""
from dataclasses import dataclass
import json
import math

import numpy as np
import pandas as pd

import config
from src.analysis.fundamental import compute_fundamental_score, extract_fundamentals
from src.analysis.sentiment import score_headlines
from src.analysis.technical import add_all_indicators, score_indicator_window
from src.backtest.history import normalize
from src.models.recommender import combine_scores

MODES = ["technical", *config.SCENARIO_WEIGHTS]


@dataclass
class Report:
    curve: pd.DataFrame
    trades: pd.DataFrame
    metrics: dict


def signals(frame, mode):
    if mode not in MODES:
        raise ValueError("Unknown scoring preset.")
    if mode != "technical" and "Info" not in frame:
        raise ValueError("Composite presets require dated Info and Headlines. Use technical for prices alone.")
    # All rolling and exponential indicators are trailing. No centered windows or backfills.
    enriched = add_all_indicators(frame[["Close"]])
    results = []
    for i, row in enumerate(frame.itertuples()):
        tech = score_indicator_window(enriched.iloc[max(0, i-20):i+1])
        if tech is None:
            score, signal = None, "WARMUP"
        elif mode == "technical":
            score = tech["score"]
            signal = ("BUY" if score >= config.BUY_SCORE_THRESHOLD else
                      "SELL" if score <= config.SELL_SCORE_THRESHOLD else "HOLD")
        elif not row.AvailableOn:
            score, signal = None, "INCOMPLETE"
        else:
            fund = compute_fundamental_score(extract_fundamentals(json.loads(row.Info)))
            news = score_headlines(json.loads(row.Headlines), "archived")
            missing = bool(fund["issues"]) or news["headline_count"] < config.MIN_HEADLINES
            score, signal, _ = combine_scores(
                {"technical": tech["score"], "fundamental": fund["score"], "sentiment": news["score"]},
                mode, missing)
        results.append((score, signal))
    return pd.DataFrame(results, index=frame.index, columns=["Score", "Signal"])


def run(frame, mode="technical", capital=10000., fee_bps=5., slippage_bps=5.,
        start=None, end=None):
    """Warm up on earlier sessions. Begin flat on the first evaluation date."""
    frame = normalize(frame)
    decisions = signals(frame, mode)
    ready = decisions.index[decisions.Signal != "WARMUP"]
    if ready.empty:
        raise ValueError("Insufficient indicator history. Include at least 50 earlier sessions.")
    sample = frame[["Close"]].join(decisions).loc[ready[0]:]
    if start or end:
        sample = sample.loc[pd.Timestamp(start) if start else None:pd.Timestamp(end) if end else None]
    if len(sample) < 3:
        raise ValueError("Need at least three evaluation dates after indicator warm-up.")
    if (sample.Signal.iloc[:-2] == "INCOMPLETE").all():
        raise ValueError("No actionable dates with sufficient archived evidence.")
    return simulate(sample, capital, fee_bps, slippage_bps)


def simulate(sample, capital, fee_bps, slippage_bps):
    if not math.isfinite(capital) or capital <= 0:
        raise ValueError("Capital must be positive and finite.")
    if not (0 <= fee_bps < 10000 and 0 <= slippage_bps < 10000 and fee_bps + slippage_bps < 10000):
        raise ValueError("Costs must be nonnegative and total less than 10,000 basis points.")
    cost = (fee_bps + slippage_bps) / 10000
    cash = capital
    shares = fees = 0.
    held = 0
    trades, curve = [], []
    last = len(sample) - 1
    for i, (day, price, score, decision) in enumerate(sample.itertuples(name=None)):
        prior = sample.Signal.iat[i-1] if i else None
        action = ""
        if shares and (prior == "SELL" or i == last):
            gross = shares * price
            fees += gross * cost
            cash = gross * (1 - cost)
            shares = 0.
            action = "SELL" if prior == "SELL" else "END"
            trades.append((entry_signal, entry_day, entry_price,
                           sample.index[i-1] if action == "SELL" else pd.NaT,
                           day, price, action, cash - entry_cash, 100 * (cash / entry_cash - 1)))
        elif not shares and prior == "BUY" and i < last:
            entry_signal, entry_day, entry_price, entry_cash = sample.index[i-1], day, price, cash
            shares = cash / (price * (1 + cost))
            fees += shares * price * cost
            cash = 0.
            action = "BUY"
        held += int(shares > 0)
        # The benchmark can enter no earlier than the strategy, at the second close.
        benchmark = capital if i == 0 else capital / (1 + cost) * price / sample.Close.iat[1]
        if i == last:
            benchmark *= 1 - cost
        curve.append((action, shares, cash + shares * price, benchmark, fees))

    daily = sample.copy()
    daily[["Fill", "Shares", "Equity", "BuyHold", "Costs"]] = pd.DataFrame(curve, index=daily.index)
    daily["DrawdownPct"] = 100 * (daily.Equity / daily.Equity.cummax() - 1)
    ledger = pd.DataFrame(trades, columns=["EntrySignal", "Entry", "EntryClose", "ExitSignal",
                                          "Exit", "ExitClose", "Reason", "NetPnL", "ReturnPct"])
    returns = daily.Equity.pct_change().dropna()
    years = (daily.index[-1] - daily.index[0]).days / 365.25
    gain, benchmark_gain = cash / capital - 1, benchmark / capital - 1
    sigma = returns.std()
    win = ledger.NetPnL[ledger.NetPnL > 0].sum()
    loss = -ledger.NetPnL[ledger.NetPnL < 0].sum()
    metrics = {
        "Final equity": cash, "Net return %": gain * 100,
        "Buy and hold %": benchmark_gain * 100,
        "Excess (pp)": (gain - benchmark_gain) * 100,
        "CAGR %": 100 * ((cash / capital) ** (1 / years) - 1) if years >= 1 else None,
        "Max drawdown %": daily.DrawdownPct.min(),
        "Annual volatility %": 100 * sigma * math.sqrt(252),
        "Sharpe": math.sqrt(252) * returns.mean() / sigma if sigma > 1e-12 else None,
        "Exposure %": 100 * held / last, "Trading costs": fees,
        "Round trips": len(trades),
        "Win rate %": 100 * (ledger.NetPnL > 0).mean() if trades else None,
        "Profit factor": win / loss if loss else None,
        "Mean trade P&L": ledger.NetPnL.mean() if trades else None,
        "Incomplete sessions": int((daily.Signal == "INCOMPLETE").sum()),
    }
    return Report(daily, ledger, metrics)
