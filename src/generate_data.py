"""Seeded synthetic data generator: University Fee Portal payments.

Scenario 4 of DS-505. Compulsory fraud patterns:
  1. duplicate_challan      - same challan paid again after it was paid
  2. one_account_many       - one payer account pays for many students
  3. instant_refund         - refund requested right after payment
Extra patterns: amount_mismatch, night_bulk, looks_normal.
Some legitimate rows look suspicious (a parent paying for siblings,
a late-night payment before the deadline, a genuine refund), and some
fraud looks normal, so the problem is not trivial.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_ROWS = 22_000
N_STUDENTS = 1_500
ROOT = Path(__file__).resolve().parent.parent

PROGRAMS = ["BS Agriculture", "BS Computer Science", "BBA", "DVM",
            "BS Food Science", "MSc Agronomy"]
FEE_TYPES = ["tuition", "hostel", "exam", "transport", "library"]
METHODS = ["bank_transfer", "debit_card", "mobile_wallet", "cash_voucher"]
CHANNELS = ["web_portal", "mobile_app", "bank_counter", "agent_shop"]

DATA_DICTIONARY = [
    ("transaction_id", "string", "Unique payment id", "T000001", "id"),
    ("student_id", "string", "Student whose fee is paid", "S0420", "id"),
    ("payer_account_id", "string", "Account that made the payment",
     "A1107", "id"),
    ("challan_id", "string", "Fee challan (invoice) number", "CH88410",
     "id"),
    ("timestamp", "timestamp", "Date and time of payment",
     "2026-01-14 10:32:00", "feature"),
    ("semester", "categorical", "Semester of study (1-8)", "4", "feature"),
    ("program", "categorical", "Degree program", "BS Agriculture",
     "feature"),
    ("fee_type", "categorical", "Kind of fee", "tuition", "feature"),
    ("challan_amount_pkr", "numeric", "Amount printed on challan (PKR)",
     "68500", "feature"),
    ("amount_paid_pkr", "numeric", "Amount actually paid (PKR)", "68500",
     "feature"),
    ("payment_method", "categorical", "How the fee was paid",
     "bank_transfer", "feature"),
    ("channel", "categorical", "Where payment was made", "web_portal",
     "feature"),
    ("is_new_device", "boolean", "First payment from this device",
     "False", "feature"),
    ("account_age_days", "numeric", "Age of payer account in days", "730",
     "feature"),
    ("minutes_since_prev_payment", "numeric",
     "Minutes since payer's previous payment", "4320", "feature"),
    ("payments_last_hour", "numeric",
     "Payments by this account in last hour", "1", "feature"),
    ("students_paid_by_account_7d", "numeric",
     "Different students this account paid for in 7 days", "1", "feature"),
    ("challan_paid_before", "boolean",
     "This challan was already paid before", "False", "feature"),
    ("refund_requested", "boolean", "A refund was requested", "False",
     "feature"),
    ("hours_to_refund_request", "numeric",
     "Hours from payment to refund request (999 = none)", "999",
     "feature"),
    ("is_fraud", "boolean", "Label: 1 = fraud/suspicious, 0 = genuine",
     "0", "label"),
    ("fraud_pattern", "categorical", "Which pattern, or 'none'",
     "none", "label"),
]


def _base_rows(rng, n):
    """Generate ordinary-looking payment rows."""
    students = rng.integers(0, N_STUDENTS, n)
    start = pd.Timestamp("2026-01-01")
    minutes = rng.integers(0, 90 * 24 * 60, n)
    # Most payments happen in daytime: pull hours toward 8-20.
    ts = start + pd.to_timedelta(minutes, unit="m")
    hour = np.where(rng.random(n) < 0.85,
                    rng.integers(8, 21, n), ts.hour)
    ts = ts.normalize() + pd.to_timedelta(hour, unit="h") \
        + pd.to_timedelta(rng.integers(0, 60, n), unit="m")
    fee_base = {"tuition": 68500, "hostel": 24000, "exam": 6500,
                "transport": 12000, "library": 3000}
    fee_type = rng.choice(FEE_TYPES, n, p=[.45, .2, .15, .12, .08])
    challan_amt = np.array([fee_base[f] for f in fee_type], dtype=float)
    challan_amt *= rng.normal(1.0, 0.08, n)
    df = pd.DataFrame({
        "student_id": [f"S{s:04d}" for s in students],
        # Usually the student (or family) account pays: one account per
        # student, sometimes shared by siblings.
        "payer_account_id": [f"A{s:04d}" for s in students],
        "challan_id": [f"CH{rng.integers(10000, 99999)}" for _ in range(n)],
        "timestamp": ts,
        "semester": rng.integers(1, 9, n).astype(str),
        "program": rng.choice(PROGRAMS, n),
        "fee_type": fee_type,
        "challan_amount_pkr": challan_amt.round(0),
        "amount_paid_pkr": challan_amt.round(0),
        "payment_method": rng.choice(METHODS, n, p=[.45, .25, .2, .1]),
        "channel": rng.choice(CHANNELS, n, p=[.55, .25, .12, .08]),
        "is_new_device": rng.random(n) < 0.06,
        "account_age_days": rng.integers(30, 2500, n),
        "minutes_since_prev_payment": rng.integers(600, 60000, n).astype(float),
        "payments_last_hour": rng.choice([0, 1, 2], n, p=[.8, .17, .03]),
        "students_paid_by_account_7d": rng.choice(
            [1, 2, 3], n, p=[.88, .09, .03]),
        "challan_paid_before": rng.random(n) < 0.01,
        "refund_requested": rng.random(n) < 0.01,
        "hours_to_refund_request": 999.0,
    })
    mask = df["refund_requested"]
    df.loc[mask, "hours_to_refund_request"] = rng.uniform(48, 720,
                                                          mask.sum())
    return df


def generate(n_rows=N_ROWS, seed=SEED):
    """Return the synthetic fee-portal dataset as a DataFrame."""
    rng = np.random.default_rng(seed)
    fraud_rate = 0.022
    n_fraud = int(n_rows * fraud_rate)
    n_legit = n_rows - n_fraud
    legit = _base_rows(rng, n_legit)
    legit["is_fraud"] = 0
    legit["fraud_pattern"] = "none"

    # ~3% of legitimate rows look suspicious: parent paying for several
    # siblings, deadline-night payment, genuine quick refund, new device.
    sus = rng.random(n_legit) < 0.03
    idx = legit.index[sus]
    legit.loc[idx, "students_paid_by_account_7d"] = rng.integers(
        3, 7, len(idx))
    legit.loc[idx, "payments_last_hour"] = rng.integers(2, 6, len(idx))
    legit.loc[idx, "is_new_device"] = rng.random(len(idx)) < 0.5
    legit.loc[idx, "minutes_since_prev_payment"] = rng.uniform(
        5, 300, len(idx))

    patterns = (["duplicate_challan"] * 30 + ["one_account_many"] * 25
                + ["instant_refund"] * 20 + ["amount_mismatch"] * 10
                + ["night_bulk"] * 8 + ["looks_normal"] * 7)
    fraud = _base_rows(rng, n_fraud)
    fraud["is_fraud"] = 1
    fraud["fraud_pattern"] = rng.choice(patterns, n_fraud)

    for name, group in fraud.groupby("fraud_pattern"):
        i = group.index
        k = len(i)
        if name == "duplicate_challan":
            # Same challan paid again; flag usually (not always) visible.
            fraud.loc[i, "challan_paid_before"] = rng.random(k) < 0.85
            fraud.loc[i, "minutes_since_prev_payment"] = rng.uniform(
                10, 4000, k)
        elif name == "one_account_many":
            fraud.loc[i, "students_paid_by_account_7d"] = rng.integers(
                6, 45, k)
            fraud.loc[i, "payments_last_hour"] = rng.integers(3, 15, k)
            fraud.loc[i, "minutes_since_prev_payment"] = rng.uniform(
                1, 90, k)
            fraud.loc[i, "payer_account_id"] = rng.choice(
                [f"A9{j:03d}" for j in range(25)], k)
            fraud.loc[i, "account_age_days"] = rng.integers(5, 400, k)
        elif name == "instant_refund":
            fraud.loc[i, "refund_requested"] = True
            fraud.loc[i, "hours_to_refund_request"] = rng.uniform(
                0.1, 6, k)
        elif name == "amount_mismatch":
            factor = rng.choice([0.3, 0.5, 1.6, 2.2, 3.0], k)
            fraud.loc[i, "amount_paid_pkr"] = (
                fraud.loc[i, "challan_amount_pkr"] * factor).round(0)
        elif name == "night_bulk":
            ts = pd.to_datetime(fraud.loc[i, "timestamp"])
            fraud.loc[i, "timestamp"] = ts.dt.normalize() \
                + pd.to_timedelta(rng.integers(0, 5, k), unit="h") \
                + pd.to_timedelta(rng.integers(0, 60, k), unit="m")
            fraud.loc[i, "payments_last_hour"] = rng.integers(4, 12, k)
            fraud.loc[i, "students_paid_by_account_7d"] = rng.integers(
                4, 20, k)
        # looks_normal: leave as ordinary rows on purpose.

    df = pd.concat([legit, fraud], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    df.insert(0, "transaction_id", [f"T{j:06d}" for j in range(len(df))])
    return df


def main():
    """Write full data + 1,000-row sample to data/."""
    df = generate()
    (ROOT / "data").mkdir(exist_ok=True)
    df.to_csv(ROOT / "data" / "transactions.csv", index=False)
    df.head(1000).to_csv(ROOT / "data" / "sample_transactions.csv",
                         index=False)
    print(f"rows={len(df)} students={df.student_id.nunique()} "
          f"fraud={df.is_fraud.sum()} rate={df.is_fraud.mean():.2%}")
    print(df.fraud_pattern.value_counts().to_string())


if __name__ == "__main__":
    main()
