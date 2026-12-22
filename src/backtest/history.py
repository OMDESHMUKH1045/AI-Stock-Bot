"""Immutable daily datasets. Only the import command may request external prices."""
from contextlib import closing
from datetime import date, datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import sqlite3

import pandas as pd

from src.data.quality import checked_history

DEFAULT_DB = ".research/history.sqlite3"
EXTRA = ("AvailableOn", "Info", "Headlines")


def read_csv(source):
    """Require an explicit close series and optional dated daily evidence."""
    df = pd.read_csv(source, dtype=str, keep_default_na=False)
    if not {"Date", "Close"} <= set(df):
        raise ValueError("CSV requires Date and Close columns.")
    if not df.Date.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("Expected YYYY-MM-DD dates.")
    df.index = pd.to_datetime(df.pop("Date"), format="%Y-%m-%d")
    return normalize(df)


def normalize(df):
    frame = checked_history(df, offline=True)
    frame.index = frame.index.tz_localize(None).normalize()
    if frame.index[-1].date() > datetime.now(timezone.utc).date():
        raise ValueError("Historical data cannot include future sessions.")
    data = frame[["Close"]].astype(float).copy()
    data.index.name = "Date"
    if not set(EXTRA).intersection(frame):
        return data
    if not set(EXTRA) <= set(frame):
        raise ValueError("Include AvailableOn, Info and Headlines together.")
    for col in EXTRA:
        data[col] = frame[col]
    for row in data.itertuples():
        if not any((row.AvailableOn, row.Info, row.Headlines)):
            continue
        try:
            stamp = date.fromisoformat(row.AvailableOn)
            info, titles = json.loads(row.Info), json.loads(row.Headlines)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Malformed evidence at {row.Index.date()}") from exc
        if not 1 <= (row.Index.date() - stamp).days <= 7:
            raise ValueError("Evidence must be available 1–7 calendar days before the decision.")
        if not isinstance(info, dict) or not isinstance(titles, list) or not all(
                isinstance(t, str) for t in titles):
            raise ValueError("Info must be a JSON object and Headlines an array of titles.")
    return data


def connect(db):
    path = Path(db)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript("""
        CREATE TABLE IF NOT EXISTS datasets(
          id TEXT PRIMARY KEY, symbol TEXT NOT NULL, source TEXT NOT NULL,
          imported TEXT NOT NULL, evidence INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS bars(
          dataset TEXT REFERENCES datasets(id), day TEXT, close REAL NOT NULL CHECK(close>0),
          available TEXT, info TEXT, titles TEXT, PRIMARY KEY(dataset,day));
    """)
    return con


def archive(db, symbol, source, df):
    frame = normalize(df)
    symbol = symbol.strip().upper()
    if not symbol or not source.strip():
        raise ValueError("A ticker and data source are required.")
    rows = [(r.Index.date().isoformat(), r.Close, getattr(r, "AvailableOn", ""),
             getattr(r, "Info", ""), getattr(r, "Headlines", "")) for r in frame.itertuples()]
    evidence = int("Info" in frame)
    key = sha256(json.dumps([symbol, source, evidence, rows], allow_nan=False).encode()).hexdigest()[:20]
    with closing(connect(db)) as con, con:
        inserted = con.execute("INSERT OR IGNORE INTO datasets VALUES (?,?,?,?,?)",
                               (key, symbol, source, datetime.now(timezone.utc).isoformat(), evidence))
        if inserted.rowcount:
            con.executemany("INSERT INTO bars VALUES (?,?,?,?,?,?)", [(key, *r) for r in rows])
    return key


def catalog(db):
    with closing(connect(db)) as con:
        return pd.read_sql_query("""
          SELECT id, symbol, source, imported, evidence, min(day) AS first_day,
                 max(day) AS last_day, count(*) AS sessions
          FROM datasets JOIN bars ON datasets.id=bars.dataset
          GROUP BY id ORDER BY imported DESC""", con)


def load(db, key):
    with closing(connect(db)) as con:
        meta = con.execute("SELECT evidence FROM datasets WHERE id=?", (key,)).fetchone()
        if not meta:
            raise ValueError("Unknown dataset. Use history --list.")
        frame = pd.read_sql_query("""
          SELECT day AS Date, close AS Close, available AS AvailableOn, info AS Info,
                 titles AS Headlines FROM bars WHERE dataset=? ORDER BY day""",
                                  con, params=[key], parse_dates=["Date"], index_col="Date")
    return normalize(frame if meta[0] else frame[["Close"]])
