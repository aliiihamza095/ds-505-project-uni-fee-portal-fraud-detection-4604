"""Business rules and Approve / Review / Block decision logic.

Rules use plain, explainable conditions a fee-office officer would use.
The model score and the rules are combined: a hard rule can block, a
soft rule or a medium score sends the payment to manual review.
"""
import pandas as pd

# Cost assumptions (PKR), university fee-office context.
COST_MISSED_FRAUD = 40_000     # refund/chargeback + fee revenue lost
COST_MANUAL_REVIEW = 1_000     # staff time to verify one payment
COST_BLOCKED_GENUINE = 5_000   # student complaint, late-fee waiver, rework

# (condition, action, reason, false-positive risk)
RULES_TABLE = [
    ("Challan was already paid before", "Block",
     "Duplicate challan payment", "Low: genuine retries are rare"),
    ("One account paid for >= 10 students in 7 days", "Block",
     "Agent / stolen account paying many students",
     "Medium: a hostel warden or class rep may pay for many"),
    ("Refund requested within 2 hours of payment", "Review",
     "Pay-then-refund abuse", "Low-medium: genuine mistakes happen"),
    ("Amount paid differs from challan by > 20%", "Review",
     "Amount mismatch with challan",
     "Medium: partial payments and scholarships"),
    ("One account paid for >= 5 students in 7 days", "Review",
     "Unusual number of students per account",
     "Medium: parents with several children enrolled"),
    (">= 5 payments in one hour from one account", "Review",
     "Velocity burst", "Low-medium: deadline-day rush"),
    ("Night payment (00:00-05:00) from a new device", "Review",
     "Unusual hour plus unknown device",
     "Medium: students pay late before deadlines"),
]


def apply_rules(row):
    """Return (hard_block, soft_reasons) for one transaction row."""
    hard = []
    soft = []
    if bool(row.get("challan_paid_before", False)):
        hard.append("challan already paid (duplicate challan)")
    if row.get("students_paid_by_account_7d", 1) >= 10:
        hard.append("one account paid for >=10 students in 7 days")
    if row.get("refund_requested") and \
            row.get("hours_to_refund_request", 999) <= 2:
        soft.append("refund requested within 2 hours")
    challan = row.get("challan_amount_pkr", 0) or 0
    if challan > 0:
        ratio = row.get("amount_paid_pkr", 0) / challan
        if ratio < 0.8 or ratio > 1.2:
            soft.append("amount differs from challan by >20%")
    if 5 <= row.get("students_paid_by_account_7d", 1) < 10:
        soft.append("one account paid for >=5 students in 7 days")
    if row.get("payments_last_hour", 0) >= 5:
        soft.append(">=5 payments in one hour")
    ts = pd.to_datetime(row.get("timestamp"), errors="coerce")
    if pd.notna(ts) and ts.hour < 5 and bool(row.get("is_new_device")):
        soft.append("night payment from a new device")
    return hard, soft


def decide(score, row, review_threshold=0.15, block_threshold=0.85):
    """Combine model score + rules into (decision, reason)."""
    hard, soft = apply_rules(row)
    if hard:
        return "Block", "; ".join(hard)
    if score >= block_threshold:
        return "Block", f"very high fraud score ({score:.2f})"
    reasons = list(soft)
    if score >= review_threshold:
        reasons.append(f"fraud score {score:.2f} above review threshold")
    if reasons:
        return "Review", "; ".join(reasons)
    return "Approve", "no rule triggered and low fraud score"
