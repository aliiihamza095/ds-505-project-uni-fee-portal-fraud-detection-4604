"""Build the PDF report (reports/DS505_Report.pdf) with ReportLab."""
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from generate_data import DATA_DICTIONARY
from rules import (COST_BLOCKED_GENUINE, COST_MANUAL_REVIEW,
                   COST_MISSED_FRAUD, RULES_TABLE)

ROOT = Path(__file__).resolve().parent.parent
ROLL_NO = "2345"


def main():
    """Assemble all report sections from saved results and figures."""
    results = json.loads((ROOT / "reports" / "results.json").read_text())
    bench_path = ROOT / "reports" / "benchmark.json"
    bench = json.loads(bench_path.read_text()) if bench_path.exists() \
        else None
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontSize=15,
                        spaceBefore=14)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=12)
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=10.5,
                          leading=15, spaceAfter=6)
    cap = ParagraphStyle("cap", parent=body, fontSize=9,
                         textColor=colors.grey)
    story = []

    def P(text, style=body):
        story.append(Paragraph(text, style))

    def S(h=0.4):
        story.append(Spacer(1, h * cm))

    def tbl(data, widths=None):
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1565c0")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#e3f2fd")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        story.append(t)
        S(0.3)

    def fig(name, caption):
        path = ROOT / "reports" / "figures" / name
        if path.exists():
            story.append(Image(str(path), width=13 * cm, height=7.6 * cm))
            P(caption, cap)
            S(0.3)

    # Cover page
    S(4)
    P("Fraud and Suspicious Transaction Detection", h1)
    P("University Fee Portal Scenario", h2)
    P("DS-505 Data Mining - Semester Project", body)
    P("MNS University of Agriculture, Multan", body)
    S(1.0)
    P(f"Student Roll No: {ROLL_NO}", body)
    P("Git repository: https://github.com/&lt;your-username&gt;/"
      "DS-505-project-2345 (final commit hash is recorded in README.md)",
      body)
    story.append(PageBreak())

    P("1. Introduction and Scenario", h1)
    P("Students pay semester fees through the university fee portal using "
      "bank transfers, cards and mobile wallets. Fraud and abuse in this "
      "channel include paying the same challan twice to claim a refund, "
      "one agent account paying fees for many students with stolen or "
      "misused accounts, and requesting a refund immediately after "
      "payment. This project builds a system that scores every fee "
      "payment and combines the model score with business rules into an "
      "Approve / Review / Block decision for the fee office.")

    P("2. Data Generation and Data Dictionary", h1)
    P("A seeded generator (src/generate_data.py, seed 42) creates 22,000 "
      "synthetic payments for 1,500 students; 484 (2.20%) are fraud. "
      "Compulsory patterns: duplicate challan payments (156), many "
      "students paid through one account (109), refund requested right "
      "after payment (92). Extra patterns: amount mismatch with the "
      "challan (48), night-time bulk payments (39), and fraud that looks "
      "normal (40). About 3% of genuine payments look suspicious (a "
      "parent paying for siblings, a deadline-night payment), so the "
      "problem is not trivial. No real student or bank data is used.")
    tbl([["Column", "Type", "Description", "Example", "Role"]]
        + [list(r) for r in DATA_DICTIONARY],
        widths=[3.6 * cm, 2.2 * cm, 5.6 * cm, 3.2 * cm, 1.6 * cm])

    P("3. Exploratory Data Analysis", h1)
    P("Assertions confirm at least 20,000 rows, at least 100 students, a "
      "fraud rate between 1% and 3%, zero missing values and positive "
      "amounts. Outlier checks look at amounts far above the challan.")
    fig("fig1_class_balance.png",
        "Figure 1: Class balance - fraud is only 2.20% (imbalanced).")
    fig("fig2_amount_dist.png",
        "Figure 2: Amounts overlap, so amount alone cannot separate "
        "fraud from genuine payments.")
    fig("fig3_fraud_by_hour.png",
        "Figure 3: Fraud rate is higher in night hours.")
    fig("fig4_fee_and_students.png",
        "Figure 4: Fraud rises sharply when one account pays for many "
        "students.")

    P("4. Preprocessing", h1)
    P("Derived features: hour, is_night, amount_ratio (paid / challan) "
      "and log amount. All preprocessing is inside a scikit-learn "
      "Pipeline/ColumnTransformer (median imputation + scaling for "
      "numeric, one-hot encoding for categorical, passthrough for "
      "boolean) fitted on training data only. A stratified 75/25 "
      "train/test split keeps the fraud rate equal in both parts and "
      "prevents data leakage.")

    P("5. Models and Settings", h1)
    P("Baseline: majority class. Supervised: Logistic Regression (plain "
      "and class-weighted, to show the imbalance effect) and Random "
      "Forest (300 trees, balanced subsample weights). Anomaly "
      "detection: Isolation Forest (contamination 2.2%). Fixed seed 42 "
      "everywhere.")

    P("6. Business Rules", h1)
    tbl([["Condition", "Action", "Reason", "False-positive risk"]]
        + [list(r) for r in RULES_TABLE],
        widths=[5.2 * cm, 1.8 * cm, 4.4 * cm, 4.8 * cm])

    P("7. Results", h1)
    P(f"Held-out test set: {results['test_rows']} payments, "
      f"{results['test_fraud']} fraud. Metrics are for the fraud class; "
      "accuracy alone would be misleading because predicting 'genuine' "
      "for everything is already about 98% accurate.")
    rows = [["Model", "Precision", "Recall", "F1", "PR-AUC",
             "TP", "FP", "FN", "TN"]]
    for r in results["results"]:
        rows.append([r["model"], r["precision"], r["recall"], r["f1"],
                     r["pr_auc"], r["tp"], r["fp"], r["fn"], r["tn"]])
    tbl(rows, widths=[5.4 * cm] + [1.45 * cm] * 8)
    P("Class weighting raises Logistic Regression recall but lowers "
      "precision: the imbalance-handling trade-off. Random Forest is "
      "the best model and is saved for predict.py and the dashboard. "
      "Isolation Forest is weaker because it never sees labels, but it "
      "can flag new, unseen abuse patterns.")

    P("8. Public Benchmark Experiment", h1)
    if bench:
        P(f"The same approach was repeated on the OpenML creditcard "
          f"dataset (id 1597, licence ODC-By v1.0): {bench['rows']:,} "
          f"transactions, {bench['fraud']} fraud.")
        rows = [["Model", "Precision", "Recall", "F1", "PR-AUC",
                 "TP", "FP", "FN", "TN"]]
        for r in bench["results"]:
            rows.append([r["model"], r["precision"], r["recall"],
                         r["f1"], r["pr_auc"], r["tp"], r["fp"],
                         r["fn"], r["tn"]])
        tbl(rows, widths=[5.4 * cm] + [1.45 * cm] * 8)
    else:
        P("Benchmark results file not found; run src/benchmark.py.")

    P("9. Cost Analysis and Decision Logic", h1)
    tbl([["Outcome", "Assumed cost (PKR)", "Why"],
         ["Missed fraud", f"{COST_MISSED_FRAUD:,}",
          "Refund/chargeback and lost fee revenue"],
         ["Manual review", f"{COST_MANUAL_REVIEW:,}",
          "Fee-office staff time to verify"],
         ["Blocked genuine payment", f"{COST_BLOCKED_GENUINE:,}",
          "Student complaint, late-fee waiver, rework"]],
        widths=[5 * cm, 3.5 * cm, 7.7 * cm])
    P(f"The review threshold ({results['review_threshold']}) minimises "
      f"expected cost on held-out data (about PKR "
      f"{results['expected_cost_pkr']:,}). Decision logic: a hard rule "
      "(duplicate challan, or one account paying for 10+ students) or a "
      "score of 0.85+ blocks; a soft rule or a score above the review "
      "threshold sends the payment to manual review; otherwise it is "
      "approved. Every decision carries a human-readable reason.")

    P("10. Level 2: Streamlit Dashboard (Option A)", h1)
    P("dashboard/app.py lets fee-office staff upload a CSV of payments "
      "or enter one payment and see the decision, fraud score and "
      "reason, plus summary charts: flagged payments by hour, by fee "
      "type, and the Approve/Review/Block split. Scored results can be "
      "downloaded as CSV. Run with: python -m streamlit run "
      "dashboard/app.py")

    P("11. Testing", h1)
    tbl([["Component", "Input", "Expected", "Actual"],
         ["Generator", "generate(5000)", "5000 rows, fraud 1-3%",
          "Pass (pytest)"],
         ["Seeded generator", "same seed twice", "identical data",
          "Pass (pytest)"],
         ["Compulsory patterns", "generate(20000)",
          "3 compulsory patterns present", "Pass (pytest)"],
         ["Features", "normal payment row",
          "amount_ratio=1, hour set", "Pass (pytest)"],
         ["Duplicate challan rule", "challan_paid_before=True",
          "Block", "Pass (pytest)"],
         ["Many-students rule", "15 students / account", "Block",
          "Pass (pytest)"],
         ["Instant refund rule", "refund after 1 hour", "Review",
          "Pass (pytest)"],
         ["Normal / high score", "score 0.01 / 0.95",
          "Approve / Block", "Pass (pytest)"],
         ["predict.py", "1,000-row sample CSV",
          "decision + reason per row", "Pass (see README)"],
         ["Dashboard", "headless launch", "page loads (HTTP 200)",
          "Pass (smoke test)"]],
        widths=[3.6 * cm, 4.4 * cm, 4.4 * cm, 3.8 * cm])

    P("12. Ethics and Limitations", h1)
    P("Blocking a genuine student can delay enrolment and cause "
      "late-fee penalties, so hard blocks are limited to clear abuse "
      "and everything else goes to human review with a reason. Rules "
      "about 'many students per account' can affect parents, wardens "
      "and class representatives, which is why the false-positive risk "
      "is documented per rule. The data is synthetic: real portal data "
      "will differ, thresholds must be re-tuned, and the model must be "
      "monitored for drift and for unfair impact across programs.")

    P("13. Problems Faced and Solutions", h1)
    P("Class imbalance made accuracy meaningless, so precision, recall, "
      "F1 and PR-AUC are reported instead. Early fraud patterns were "
      "too easy to separate, so suspicious-looking genuine payments "
      "and normal-looking fraud were added. The default 0.5 threshold "
      "was not cost-optimal, so the threshold is chosen by minimising "
      "expected PKR cost.")

    P("14. Declaration of AI-Tool Use", h1)
    P("A generative-AI assistant (Muse, 'Rocky') was used to help "
      "design the data generator, write and debug code, run "
      "experiments and draft this report, following the project "
      "requirements given by the student. The student remains "
      "responsible for explaining every part of the submitted work.")

    P("15. Conclusion", h1)
    P("A seeded synthetic fee-portal dataset with the compulsory fraud "
      "patterns, a leakage-free pipeline, compared models, business "
      "rules and a cost-based threshold produce an explainable "
      "Approve/Review/Block system, validated again on a public "
      "benchmark and delivered through a Streamlit dashboard.")

    P("16. References", h1)
    P("[1] DS-505 Semester Project brief, MNS University of Agriculture, "
      "Multan. [2] OpenML creditcard dataset (id 1597), licence: Open "
      "Database License (ODC-By) v1.0, https://www.openml.org/d/1597. "
      "[3] scikit-learn documentation, https://scikit-learn.org. "
      "[4] Streamlit documentation, https://docs.streamlit.io.")

    out = ROOT / "reports" / "DS505_Report.pdf"
    SimpleDocTemplate(str(out), pagesize=A4,
                      leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                      topMargin=1.8 * cm, bottomMargin=1.8 * cm).build(story)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
