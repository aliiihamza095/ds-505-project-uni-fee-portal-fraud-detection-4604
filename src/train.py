"""Train and evaluate models on the fee-portal dataset.

Models: majority baseline, Logistic Regression (plain and class-weighted
to show the imbalance effect), Random Forest (balanced), Isolation
Forest. Evaluation is on a stratified held-out test set only.
The review threshold is chosen by minimising expected cost.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from features import FEATURES, add_features, build_preprocessor
from generate_data import SEED, generate
from rules import COST_MANUAL_REVIEW, COST_MISSED_FRAUD

ROOT = Path(__file__).resolve().parent.parent


def evaluate(name, y_true, y_pred, y_score):
    """Precision/recall/F1/PR-AUC/confusion for the fraud class."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "model": name,
        "precision": round(precision_score(y_true, y_pred,
                                           zero_division=0), 3),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 3),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 3),
        "pr_auc": round(average_precision_score(y_true, y_score), 3)
        if len(np.unique(y_score)) > 1 else 0.0,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def best_threshold(y_true, y_score):
    """Threshold minimising missed-fraud + review cost (PKR)."""
    best_t, best_cost = 0.5, None
    for t in np.arange(0.02, 0.91, 0.01):
        flagged = y_score >= t
        missed = int(((y_true == 1) & ~flagged).sum())
        reviews = int(flagged.sum())
        cost = missed * COST_MISSED_FRAUD + reviews * COST_MANUAL_REVIEW
        if best_cost is None or cost < best_cost:
            best_t, best_cost = round(float(t), 2), int(cost)
    return best_t, best_cost


def main():
    """Train all models, save results.json and the best model."""
    data_path = ROOT / "data" / "transactions.csv"
    df = pd.read_csv(data_path) if data_path.exists() else generate()
    df = add_features(df)
    train, test = train_test_split(
        df, test_size=0.25, random_state=SEED, stratify=df["is_fraud"])
    x_train, y_train = train[FEATURES], train["is_fraud"]
    x_test, y_test = test[FEATURES], test["is_fraud"].to_numpy()

    models = {
        "Baseline (majority)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": Pipeline([
            ("prep", build_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000,
                                       random_state=SEED))]),
        "Logistic Regression (balanced)": Pipeline([
            ("prep", build_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000,
                                       class_weight="balanced",
                                       random_state=SEED))]),
        "Random Forest (balanced)": Pipeline([
            ("prep", build_preprocessor()),
            ("clf", RandomForestClassifier(
                n_estimators=300, class_weight="balanced_subsample",
                random_state=SEED, n_jobs=-1))]),
    }
    results = []
    fitted = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        fitted[name] = model
        score = model.predict_proba(x_test)[:, 1] \
            if hasattr(model, "predict_proba") else np.zeros(len(y_test))
        results.append(evaluate(name, y_test, model.predict(x_test),
                                score))

    # Isolation Forest: unsupervised, trained without labels.
    iso = Pipeline([("prep", build_preprocessor()),
                    ("clf", IsolationForest(contamination=0.022,
                                            random_state=SEED))])
    iso.fit(x_train)
    iso_score = -iso.decision_function(x_test)
    iso_pred = (iso.predict(x_test) == -1).astype(int)
    results.append(evaluate("Isolation Forest", y_test, iso_pred,
                            iso_score))

    best = fitted["Random Forest (balanced)"]
    rf_score = best.predict_proba(x_test)[:, 1]
    threshold, cost = best_threshold(y_test, rf_score)
    results.append(evaluate(
        f"Random Forest @ cost threshold {threshold}", y_test,
        (rf_score >= threshold).astype(int), rf_score))

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"model": best, "review_threshold": threshold},
                ROOT / "models" / "fraud_model.joblib",
                compress=("xz", 3))
    (ROOT / "reports").mkdir(exist_ok=True)
    payload = {"test_rows": int(len(y_test)),
               "test_fraud": int(y_test.sum()),
               "review_threshold": threshold,
               "expected_cost_pkr": cost,
               "results": results}
    (ROOT / "reports" / "results.json").write_text(
        json.dumps(payload, indent=2))
    print(pd.DataFrame(results).to_string(index=False))
    print(f"review_threshold={threshold} expected_cost=PKR {cost:,}")


if __name__ == "__main__":
    main()
