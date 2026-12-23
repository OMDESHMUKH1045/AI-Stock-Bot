"""Portable report using only the exported tables. No web requests."""
import json
from pathlib import Path

import pandas as pd


def write_report(directory):
    root = Path(directory)
    template = Path(__file__).with_name("regime_report.html").read_text(encoding="utf-8")
    payload = {}
    for name in ("summary", "basket", "walk_forward", "results", "gaps", "risk", "sensitivity"):
        df = pd.read_csv(root / f"{name}.csv", keep_default_na=False)
        if name == "results":
            df = df.loc[df.Window == "baseline", ["Symbol", "Policy", "Net return %", "Round trips"]]
        if name == "basket":
            df = df.pivot(index="Date", columns="Policy", values="Equity").reset_index()
        payload[name] = json.loads(df.to_json(orient="records", double_precision=6))
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    (root / "report.html").write_text(template.replace("__DATA__", data), encoding="utf-8")
