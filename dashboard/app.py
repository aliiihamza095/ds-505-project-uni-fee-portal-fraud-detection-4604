"""Streamlit dashboard (Level 2, Option A): University Fee Portal.

Run:  python -m streamlit run dashboard/app.py
Upload a CSV or enter one payment to see decision, score and reason,
plus summary charts (fraud by hour, by fee type, decisions).
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from predict import score_dataframe  # noqa: E402
from rules import decide  # noqa: E402
from features import FEATURES, add_features  # noqa: E402

st.set_page_config(page_title="Fee Portal Fraud Detection", layout="wide")
st.title("University Fee Portal - Fraud & Suspicious Payment Detection")
st.write("Upload fee payments or enter one payment. The system returns "
         "**Approve / Review / Block** with a fraud score and reason.")

bundle = joblib.load(ROOT / "models" / "fraud_model.joblib")

tab_csv, tab_one = st.tabs(["Upload CSV", "Single payment"])

with tab_csv:
    uploaded = st.file_uploader("Fee payments CSV", type="csv")
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        scored = score_dataframe(df, bundle)
        st.subheader("Decisions")
        st.dataframe(scored[["transaction_id", "student_id",
                             "amount_paid_pkr", "fraud_score",
                             "decision", "reason"]]
                     if "transaction_id" in scored else scored)
        st.download_button("Download scored CSV",
                           scored.to_csv(index=False),
                           "scored_payments.csv", "text/csv")
        st.subheader("Summary charts")
        col1, col2, col3 = st.columns(3)
        scored["hour"] = pd.to_datetime(scored["timestamp"]).dt.hour
        with col1:
            st.write("Flagged (Review+Block) by hour")
            flagged = scored[scored.decision != "Approve"]
            st.bar_chart(flagged.groupby("hour").size())
        with col2:
            st.write("Flagged by fee type")
            st.bar_chart(flagged.groupby("fee_type").size())
        with col3:
            st.write("Decisions")
            st.bar_chart(scored["decision"].value_counts())

with tab_one:
    with st.form("single"):
        challan = st.number_input("Challan amount (PKR)", 1000, 500000,
                                  68500)
        paid = st.number_input("Amount paid (PKR)", 1000, 500000, 68500)
        fee_type = st.selectbox("Fee type", ["tuition", "hostel", "exam",
                                             "transport", "library"])
        program = st.selectbox("Program", ["BS Agriculture",
                                           "BS Computer Science", "BBA",
                                           "DVM", "BS Food Science",
                                           "MSc Agronomy"])
        semester = st.selectbox("Semester", [str(i) for i in range(1, 9)])
        method = st.selectbox("Payment method",
                              ["bank_transfer", "debit_card",
                               "mobile_wallet", "cash_voucher"])
        channel = st.selectbox("Channel", ["web_portal", "mobile_app",
                                           "bank_counter", "agent_shop"])
        students = st.number_input(
            "Students this account paid for in 7 days", 1, 60, 1)
        per_hour = st.number_input("Payments by account in last hour",
                                   0, 30, 0)
        paid_before = st.checkbox("Challan already paid before")
        refund = st.checkbox("Refund requested")
        refund_hours = st.number_input("Hours to refund request", 0.0,
                                       999.0, 999.0)
        new_device = st.checkbox("New device")
        submitted = st.form_submit_button("Check payment")
    if submitted:
        row = pd.DataFrame([{
            "timestamp": pd.Timestamp.now(), "semester": semester,
            "program": program, "fee_type": fee_type,
            "challan_amount_pkr": challan, "amount_paid_pkr": paid,
            "payment_method": method, "channel": channel,
            "is_new_device": new_device, "account_age_days": 730,
            "minutes_since_prev_payment": 4320.0,
            "payments_last_hour": per_hour,
            "students_paid_by_account_7d": students,
            "challan_paid_before": paid_before,
            "refund_requested": refund,
            "hours_to_refund_request": refund_hours,
        }])
        featured = add_features(row)
        score = float(bundle["model"].predict_proba(
            featured[FEATURES])[:, 1][0])
        decision, reason = decide(
            score, row.iloc[0],
            review_threshold=bundle.get("review_threshold", 0.15))
        st.metric("Fraud score", f"{score:.2f}")
        st.subheader(f"Decision: {decision}")
        st.write("Reason:", reason)
