"""Pytest unit tests: generator, features, rules, decision, predict."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from features import FEATURES, add_features  # noqa: E402
from generate_data import generate  # noqa: E402
from rules import apply_rules, decide  # noqa: E402


def base_row(**overrides):
    """A normal genuine payment row, with optional overrides."""
    row = {
        "timestamp": "2026-01-14 10:30:00", "semester": "4",
        "program": "BS Agriculture", "fee_type": "tuition",
        "challan_amount_pkr": 68500, "amount_paid_pkr": 68500,
        "payment_method": "bank_transfer", "channel": "web_portal",
        "is_new_device": False, "account_age_days": 730,
        "minutes_since_prev_payment": 4320.0, "payments_last_hour": 0,
        "students_paid_by_account_7d": 1, "challan_paid_before": False,
        "refund_requested": False, "hours_to_refund_request": 999.0,
    }
    row.update(overrides)
    return row


def test_generator_size_and_fraud_rate():
    df = generate(5000, seed=1)
    assert len(df) == 5000
    assert 0.01 <= df["is_fraud"].mean() <= 0.03
    assert df["student_id"].nunique() >= 100


def test_generator_is_seeded():
    a = generate(2000, seed=7)
    b = generate(2000, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_compulsory_patterns_present():
    df = generate(20000, seed=3)
    patterns = set(df["fraud_pattern"])
    assert {"duplicate_challan", "one_account_many",
            "instant_refund"} <= patterns


def test_add_features_columns():
    df = add_features(pd.DataFrame([base_row()]))
    for col in FEATURES:
        assert col in df.columns
    assert df.loc[0, "amount_ratio"] == 1.0
    assert df.loc[0, "hour"] == 10


def test_duplicate_challan_blocks():
    decision, reason = decide(0.01, base_row(challan_paid_before=True))
    assert decision == "Block"
    assert "duplicate" in reason


def test_many_students_blocks():
    decision, _ = decide(0.01, base_row(students_paid_by_account_7d=15))
    assert decision == "Block"


def test_instant_refund_reviews():
    decision, _ = decide(0.01, base_row(refund_requested=True,
                                        hours_to_refund_request=1.0))
    assert decision == "Review"


def test_normal_payment_approves_and_high_score_blocks():
    assert decide(0.01, base_row())[0] == "Approve"
    assert decide(0.95, base_row())[0] == "Block"
    hard, soft = apply_rules(base_row())
    assert hard == [] and soft == []
