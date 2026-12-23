"""Post-replay sensitivity checks. No feedback into policy selection."""
import numpy as np
import pandas as pd


def exclusions(results, groups=None):
    """Omit one asset or one whole group at a time, keeping the other accounts unchanged."""
    base = results.loc[results.Window == "baseline"]
    returns = base.pivot(index="Symbol", columns="Policy", values="Net return %")
    labels = {"Symbol": returns.index.to_series()}
    if groups is not None:
        sectors = pd.read_csv(groups, dtype=str, keep_default_na=False)
        if not {"Symbol", "Sector"} <= set(sectors) or sectors.Symbol.duplicated().any():
            raise ValueError("Supply one Symbol,Sector row per asset.")
        sector = sectors.set_index("Symbol").Sector.reindex(returns.index)
        if sector.isna().any() or sector.str.strip().eq("").any():
            raise ValueError("Every asset needs a sector.")
        labels["Sector"] = sector
    rows = []
    for kind, label in labels.items():
        for name in sorted(label.unique()):
            kept = returns.loc[label != name]
            if not kept.empty:
                rows.append(dict(Level=kind, Excluded=name, Remaining=len(kept), **kept.mean()))
    return pd.DataFrame(rows, columns=["Level", "Excluded", "Remaining", *returns.columns])


def basket_risk(basket):
    """Common-date daily marks. Include fixed cash mixes without hindsight sizing."""
    values = basket.pivot(index="Date", columns="Policy", values="Equity")
    if values.isna().any().any():
        raise ValueError("Basket policies need the same calendar.")
    for weight in (40, 60):
        values[f"passive_{weight}"] = 10000 + weight / 100 * (values.hold - 10000)
    rows = []
    for key, equity in values.items():
        drawdown = equity / equity.cummax() - 1
        trough = drawdown.idxmin()
        peak = equity.loc[:trough].idxmax()
        after = equity.loc[trough:]
        recovered = after[after >= equity.loc[peak]]
        rows.append(dict(Policy=key, ReturnPct=(equity.iloc[-1] / equity.iloc[0] - 1) * 100,
                         DrawdownPct=drawdown.min() * 100, Peak=peak, Trough=trough,
                         Recovery=recovered.index[0] if len(recovered) else None,
                         AnnualVolPct=equity.pct_change().std() * np.sqrt(252) * 100))
    return pd.DataFrame(rows)
