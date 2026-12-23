"""FraudShield analyst dashboard.   Run from the project root:  streamlit run dashboard/app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so `src` can be imported

import pandas as pd
import streamlit as st

from src.dashboard_data import (BANDS, DESIGN_SHARE, auto_freq, band_mix, band_summary, load_model_versions,
                                load_predictions, outcome_summary, read_json, read_psi, review_queue)
from src.db import make_engine, record_outcome

st.set_page_config(page_title="FraudShield analyst dashboard", layout="wide")
st.title("FraudShield: analyst dashboard")
st.caption("Benchmark data (BAF, synthetic). Decision support only; not for real decisions. "
           "Scores rank applications and are not probabilities.")


@st.cache_resource
def get_engine():
    return make_engine()


engine = get_engine()
try:
    df = load_predictions(engine)
    versions = load_model_versions(engine)
except Exception as exc:
    st.error("Cannot reach the database. Start it with `docker compose up -d db`, then reload this page.")
    st.caption(f"Details: {type(exc).__name__}")
    st.stop()

with st.sidebar:
    st.header("View")
    options = sorted(df["model_version"].unique()) if not df.empty else []
    version = st.selectbox("Model version", options) if options else None
    st.button("Refresh")
    st.caption("Data is read live from PostgreSQL every time the page reloads.")

if df.empty:
    st.info("No predictions are stored yet. Score some applications through the API "
            "(for example `python -m src.seed_demo`) and press Refresh.")
    st.stop()

view = df[df["model_version"] == version]
summary = band_summary(view)
tab_queue, tab_mix, tab_drift, tab_model = st.tabs(
    ["Review queue", "Volume and band mix", "Drift", "Model and results"])

# ---------------------------------------------------------------- review queue
with tab_queue:
    outcomes = outcome_summary(view)
    queue = review_queue(view)
    open_count = int((queue["status"] == "open").sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Applications scored", f"{len(view):,}")
    c2.metric("High band", f"{summary.loc['high', 'share']:.1%}",
              delta=f"design {DESIGN_SHARE['high']:.0%}", delta_color="off")
    c3.metric("Medium band", f"{summary.loc['medium', 'share']:.1%}",
              delta=f"design {DESIGN_SHARE['medium']:.0%}", delta_color="off")
    c4.metric("Open reviews", f"{open_count:,}")

    st.subheader("High-band applications")
    st.dataframe(queue.head(300), hide_index=True, width="stretch", column_config={
        "id": "ID", "created_at": "Scored at", "risk_score": st.column_config.NumberColumn("Score", format="%.4f"),
        "status": "Outcome", "reasons_text": "Top reasons (log-odds pushed up)"})
    if len(queue) > 300:
        st.caption(f"Showing the top 300 of {len(queue):,} high-band applications.")

    st.subheader("Look at one application")
    open_ids = queue.loc[queue["status"] == "open", "id"].tolist() or queue["id"].tolist()
    if open_ids:
        chosen = st.selectbox("Application ID (open reviews first)", open_ids)
        row = view[view["id"] == chosen].iloc[0]
        left, right = st.columns(2)
        with left:
            st.markdown(f"**Score {row['risk_score']:.4f}, band {row['risk_band']}**")
            st.markdown("Why it scored high: inputs that pushed the score up, compared with a typical application. "
                        "This describes the model, not cause. Some categories are anonymised codes.")
            st.dataframe(pd.DataFrame(row["reasons"], columns=["feature", "value", "effect"]).astype(
                {"value": "string"}), hide_index=True, width="stretch")
        with right:
            app_rows = [{"field": k, "value": "unknown" if v is None else str(v)} for k, v in row["application"].items()]
            st.markdown("**Application as received**")
            st.dataframe(pd.DataFrame(app_rows), hide_index=True, width="stretch", height=320)

        with st.form("outcome_form"):
            st.markdown("**Record the real outcome** (this writes to the database; labels arrive late in real life)")
            decision = st.radio("Outcome", ["Fraud confirmed", "Not fraud"], horizontal=True)
            if st.form_submit_button("Save outcome"):
                record_outcome(engine, int(chosen), 1 if decision == "Fraud confirmed" else 0)
                st.success(f"Saved outcome for application {chosen}. Press Refresh to update the tables.")
    else:
        st.info("No high-band applications in this view.")

    st.caption(f"Outcomes recorded so far: {outcomes['labelled']} of {outcomes['high']} high-band applications "
               f"({outcomes['fraud']} fraud, {outcomes['not_fraud']} not fraud). "
               "With so few labels this says nothing about accuracy.")

# ---------------------------------------------------------------- volume and band mix
with tab_mix:
    st.subheader("Share of applications in each band")
    show = summary.copy()
    show["share"] = show["share"].map("{:.1%}".format)
    show["design_share"] = show["design_share"].map("{:.0%}".format)
    st.dataframe(show.rename(columns={"count": "Applications", "share": "Actual share",
                                      "design_share": "Design share"}), width="stretch")
    high_share = summary.loc["high", "share"]
    if high_share > 1.25 * DESIGN_SHARE["high"]:
        st.warning(f"The high band holds {high_share:.1%} of applications against a design of "
                   f"{DESIGN_SHARE['high']:.0%}: the review queue may exceed analyst capacity. "
                   "(Trigger used here: more than 1.25 times the design share; an illustrative rule.)")
    st.caption("Design shares come from out-of-fold scores on months 0-5. A persistent gap means the inputs "
               "or the fraud rate have moved; it is an early warning that needs no labels, not a measure of accuracy.")

    freq_choice = st.selectbox("Time bucket", ["auto", "minute", "hour", "day"])
    freq = auto_freq(view) if freq_choice == "auto" else {"minute": "min", "hour": "h", "day": "D"}[freq_choice]
    st.subheader("Applications per time bucket")
    st.bar_chart(band_mix(view, freq))

# ---------------------------------------------------------------- drift
with tab_drift:
    psi = read_psi()
    st.subheader("Input drift by month (PSI against months 0-5)")
    if psi is None:
        st.info("reports/drift_psi.csv not found. Create it with `python -m src.drift`.")
    else:
        top = psi.sort_values("max_6_7", ascending=False).head(12)
        st.bar_chart(top[["month_5", "month_6", "month_7"]], stack=False)
        n7 = int((psi["month_7"] > 0.25).sum())
        st.markdown(f"**{n7} of {len(psi)} features** have PSI above 0.25 in month 7.")
        st.caption("PSI measures how far a feature's distribution has moved. Common rules of thumb: below 0.10 "
                   "stable, 0.10 to 0.25 moderate, above 0.25 large. These are habits, not laws. Here the largest "
                   "shifts are in rolling-window features that decline steadily month after month, including inside "
                   "the training months, so a fixed PSI alarm would fire constantly on them. Drift is an early "
                   "warning; it does not by itself mean the model has become less accurate.")
        st.dataframe(top.round(3), width="stretch")

# ---------------------------------------------------------------- model and results
with tab_model:
    st.subheader("Registered model versions")
    st.dataframe(versions, hide_index=True, width="stretch")
    res = read_json("test_results.json")
    st.subheader("Test results (months 6-7, evaluated once)")
    if res is None:
        st.info("reports/test_results.json not found.")
    else:
        m, ci = res["metrics"], res["bootstrap_95"]
        a, b, c = st.columns(3)
        a.metric("PR-AUC", f"{m['pr_auc']:.3f}", delta=f"95% interval {ci['pr_auc'][0]:.3f} to {ci['pr_auc'][1]:.3f}",
                 delta_color="off")
        b.metric("Recall at 5% false-positive rate", f"{m['recall_at_fpr_5pct']:.3f}",
                 delta=f"95% interval {ci['recall_at_fpr_5pct'][0]:.3f} to {ci['recall_at_fpr_5pct'][1]:.3f}",
                 delta_color="off")
        c.metric("Recall in the top 5% reviewed", f"{m['recall_at_top_5pct']:.3f}")
        fair = pd.DataFrame(res["fairness_at_5pct_budget"]).T
        st.markdown("**Age groups at a 5% review budget**")
        st.dataframe(fair[["rows", "fraud_rate", "flagged_share", "false_positive_rate", "recall", "precision"]]
                     .rename(index={"under_50": "under 50", "50_plus": "50 and over"}).round(4), width="stretch")
        st.caption("Intervals reflect sampling variation only. Benchmark data: no claim of real-world performance. "
                   "Excluding age does not remove the gap in how often honest applicants are flagged.")