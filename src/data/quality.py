"""Daily series checks shared by reports, screening and portfolio prices."""
import numpy as np
import pandas as pd

MAX_GAP_DAYS = 7


def checked_history(frame, *, offline=False):
    if frame.empty or "Close" not in frame:
        raise ValueError("No daily closing prices. Check the symbol and data source.")
    idx = frame.index
    if not isinstance(idx, pd.DatetimeIndex) or idx.hasnans:
        raise ValueError("Invalid daily date index.")
    dates = idx.tz_localize(None).normalize()
    gaps = dates.to_series().diff().dt.days.dropna()
    if not gaps.between(1, MAX_GAP_DAYS).all():
        raise ValueError("Daily dates must be ordered, unique and at most seven days apart.")
    if not offline:
        today = pd.Timestamp.now(tz=idx.tz).date()
        age = (today - dates[-1].date()).days
        if not 0 <= age <= MAX_GAP_DAYS:
            raise ValueError(f"Latest price date {dates[-1].date()} is stale or in the future.")
    close = pd.to_numeric(frame["Close"], errors="coerce")
    if close.isna().any() or not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("Daily closing prices must be finite and positive.")
    return frame.assign(Close=close)
