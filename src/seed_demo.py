"""Score a sample of applications through the running API so the dashboard has something to show.

Only features are sent: the label column is dropped the moment the data is loaded and is never
sent to the API or stored. Default is months 6-7 (new data for the model; the same use as the drift
analysis). Use --months 0-5 for the training months.

Usage:  python -m src.seed_demo [n] [--months 6-7]      (the API must be running)
"""
import sys
from collections import Counter
from pathlib import Path

import httpx

from src.data import LABEL, MISSING_CODE_COLS, NEGATIVE_MISSING_COLS, SPLIT_COL, load_raw

ROOT = Path(__file__).resolve().parents[1]
API = "http://127.0.0.1:8000/score"
NOT_SENT = ["customer_age", "days_since_request", "month", "device_fraud_count"]  # the model does not use these


def load_features(months: str):
    """Applications from the chosen months, with the label already removed."""
    lo, hi = (int(x) for x in months.split("-"))
    raw = load_raw(ROOT / "data" / "Base.csv")
    raw = raw[(raw[SPLIT_COL] >= lo) & (raw[SPLIT_COL] <= hi)]
    return raw.drop(columns=[LABEL])


def to_api_record(row: dict) -> dict:
    r = {k: v for k, v in row.items() if k not in NOT_SENT}
    for c in MISSING_CODE_COLS:
        if r[c] == -1:
            r[c] = None
    for c in NEGATIVE_MISSING_COLS:
        if r[c] < 0:
            r[c] = None
    return r


def main(n: int = 400, months: str = "6-7") -> None:
    sample = load_features(months)
    sample = sample.sample(min(n, len(sample)), random_state=0)
    bands, not_stored, failed = Counter(), 0, 0
    with httpx.Client(timeout=120) as client:
        for i, row in enumerate(sample.to_dict("records"), 1):
            record = to_api_record(row)
            assert LABEL not in record
            try:
                r = client.post(API, json=record)
            except httpx.ConnectError:
                sys.exit("Cannot reach the API at 127.0.0.1:8000. Start it with `docker compose up -d`.")
            if r.status_code != 200:
                failed += 1
                continue
            body = r.json()
            bands[body["risk_band"]] += 1
            not_stored += body["prediction_id"] is None
            if i % 50 == 0:
                print(f"{i} of {len(sample)} scored...")
    total = sum(bands.values())
    print(f"scored {total} applications from months {months}: "
          + ", ".join(f"{b} {bands[b]} ({bands[b] / max(total, 1):.1%})" for b in ("high", "medium", "low")))
    print(f"not stored: {not_stored} | failed requests: {failed}")


if __name__ == "__main__":
    args = sys.argv[1:]
    months = args[args.index("--months") + 1] if "--months" in args else "6-7"
    numbers = [a for a in args if a.isdigit()]
    main(int(numbers[0]) if numbers else 400, months)