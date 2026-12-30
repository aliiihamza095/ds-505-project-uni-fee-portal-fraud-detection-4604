"""Exploratory data analysis with assertions and captioned plots."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from generate_data import generate

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "reports" / "figures"


def main():
    """Check the data and save four captioned figures."""
    path = ROOT / "data" / "transactions.csv"
    df = pd.read_csv(path, parse_dates=["timestamp"]) \
        if path.exists() else generate()
    assert len(df) >= 20_000, "need at least 20,000 transactions"
    assert df["student_id"].nunique() >= 100, "need at least 100 students"
    rate = df["is_fraud"].mean()
    assert 0.01 <= rate <= 0.03, f"fraud rate {rate:.2%} outside 1-3%"
    assert df.isna().sum().sum() == 0, "missing values found"
    assert (df["amount_paid_pkr"] > 0).all(), "non-positive amount"
    print(f"rows={len(df)} students={df.student_id.nunique()} "
          f"fraud={df.is_fraud.sum()} ({rate:.2%}) missing=0")
    print("outliers amount_paid_pkr > 3x challan:",
          int((df.amount_paid_pkr > 3 * df.challan_amount_pkr).sum()))
    print(df.groupby("fraud_pattern").size().to_string())

    FIG.mkdir(parents=True, exist_ok=True)
    # Fig 1: class balance
    counts = df["is_fraud"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(["Genuine", "Fraud"], counts.values,
           color=["#2e7d32", "#c62828"])
    ax.set_title("Class balance: fraud is rare (imbalanced data)")
    ax.set_ylabel("Transactions")
    fig.tight_layout(); fig.savefig(FIG / "fig1_class_balance.png",
                                    dpi=150); plt.close(fig)
    # Fig 2: amount distribution by class
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for label, name in [(0, "Genuine"), (1, "Fraud")]:
        ax.hist(df.loc[df.is_fraud == label, "amount_paid_pkr"] / 1000,
                bins=40, alpha=0.6, label=name)
    ax.set_xlabel("Amount paid (thousand PKR)")
    ax.set_ylabel("Transactions")
    ax.set_title("Amount distribution: fraud overlaps genuine amounts")
    ax.legend(); fig.tight_layout()
    fig.savefig(FIG / "fig2_amount_dist.png", dpi=150); plt.close(fig)
    # Fig 3: fraud rate by hour
    df["hour"] = df["timestamp"].dt.hour
    by_hour = df.groupby("hour")["is_fraud"].mean() * 100
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(by_hour.index, by_hour.values, color="#1565c0")
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Fraud rate (%)")
    ax.set_title("Fraud rate by hour: night hours are riskier")
    fig.tight_layout(); fig.savefig(FIG / "fig3_fraud_by_hour.png",
                                    dpi=150); plt.close(fig)
    # Fig 4: fraud rate by fee type and students-per-account
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
    by_fee = df.groupby("fee_type")["is_fraud"].mean() * 100
    axes[0].barh(by_fee.index, by_fee.values, color="#6a1b9a")
    axes[0].set_xlabel("Fraud rate (%)")
    axes[0].set_title("Fraud rate by fee type")
    by_students = df.groupby(
        pd.cut(df.students_paid_by_account_7d,
               [0, 1, 2, 4, 9, 100]))["is_fraud"].mean() * 100
    axes[1].bar([str(i) for i in by_students.index], by_students.values,
                color="#ef6c00")
    axes[1].set_xlabel("Students paid by account in 7 days")
    axes[1].set_ylabel("Fraud rate (%)")
    axes[1].set_title("More students per account = more fraud")
    axes[1].tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_fee_and_students.png", dpi=150)
    plt.close(fig)
    print("saved 4 figures to reports/figures/")


if __name__ == "__main__":
    main()
