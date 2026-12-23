"""Data access and summaries for the analyst dashboard. No Streamlit in here, so it can be tested."""
import json
from pathlib import Path

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.db import ModelVersion, Prediction

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

BANDS = ["high", "medium", "low"]
# Share of applications each band should get, from the out-of-fold scores used to set the cutoffs (src/bands.py)
DESIGN_SHARE = {"high": 0.05, "medium": 0.05, "low": 0.90}
COLUMNS = ["id", "created_at", "model_version", "risk_score", "risk_band", "review_recommended",
           "reasons", "application", "outcome", "outcome_at"]


def load_predictions(engine, limit: int = 20000) -> pd.DataFrame:
    """The most recent stored predictions, newest first."""
    with Session(engine) as s:
        rows = s.execute(select(Prediction).order_by(Prediction.id.desc()).limit(limit)).scalars().all()
        data = [dict(id=r.id, created_at=r.created_at, model_version=r.model_version, risk_score=r.risk_score,
                     risk_band=r.risk_band, review_recommended=r.review_recommended, reasons=r.reasons or [],
                     application=r.application or {}, outcome=r.outcome, outcome_at=r.outcome_at) for r in rows]
    df = pd.DataFrame(data, columns=COLUMNS)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    return df


def load_model_versions(engine) -> pd.DataFrame:
    with Session(engine) as s:
        rows = s.execute(select(ModelVersion).order_by(ModelVersion.registered_at)).scalars().all()
        return pd.DataFrame([dict(version=r.version, train_months=r.train_months, git_commit=r.git_commit,
                                  trained_at_utc=r.trained_at_utc, cutoff_high=r.cutoff_high,
                                  cutoff_medium=r.cutoff_medium) for r in rows])


def band_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Count and share of each band, next to the share the cutoffs were designed to give."""
    counts = df["risk_band"].value_counts().reindex(BANDS, fill_value=0)
    n = int(counts.sum())
    return pd.DataFrame({"count": counts, "share": counts / n if n else 0.0,
                         "design_share": pd.Series(DESIGN_SHARE)})


def auto_freq(df: pd.DataFrame) -> str:
    """Pick a time bucket that suits how long the data spans."""
    if df.empty:
        return "h"
    span = df["created_at"].max() - df["created_at"].min()
    if span <= pd.Timedelta(hours=3):
        return "min"
    if span <= pd.Timedelta(days=3):
        return "h"
    return "D"


def band_mix(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Number of applications per time bucket and band."""
    if df.empty:
        return pd.DataFrame(columns=BANDS)
    g = df.set_index("created_at").groupby([pd.Grouper(freq=freq), "risk_band"]).size().unstack(fill_value=0)
    return g.reindex(columns=BANDS, fill_value=0)


def reasons_text(reasons) -> str:
    parts = []
    for r in reasons or []:
        v = r.get("value")
        parts.append(f"{r['feature']} = {'unknown' if v is None else v} (+{r['effect']:.2f})")
    return "; ".join(parts)


def outcome_label(v) -> str:
    if v is None or pd.isna(v):
        return "open"
    return "fraud" if int(v) == 1 else "not fraud"


def review_queue(df: pd.DataFrame) -> pd.DataFrame:
    """High-band applications: open ones first, then by score."""
    q = df[df["risk_band"] == "high"].copy()
    q["status"] = q["outcome"].map(outcome_label)
    q["reasons_text"] = q["reasons"].map(reasons_text)
    q["_closed"] = (q["status"] != "open").astype(int)
    q = q.sort_values(["_closed", "risk_score"], ascending=[True, False])
    return q[["id", "created_at", "risk_score", "status", "reasons_text"]].reset_index(drop=True)


def outcome_summary(df: pd.DataFrame) -> dict:
    high = df[df["risk_band"] == "high"]
    labelled = high[high["outcome"].notna()]
    return {"high": int(len(high)), "labelled": int(len(labelled)),
            "fraud": int((labelled["outcome"] == 1).sum()), "not_fraud": int((labelled["outcome"] == 0).sum())}


def read_json(name: str):
    path = REPORTS / name
    return json.loads(path.read_text()) if path.exists() else None


def read_psi():
    path = REPORTS / "drift_psi.csv"
    return pd.read_csv(path, index_col=0) if path.exists() else None