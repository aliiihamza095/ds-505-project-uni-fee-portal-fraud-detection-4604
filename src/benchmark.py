"""Public benchmark experiment: OpenML creditcard dataset (id 1597).

Licence: Open Database License (ODC-By) v1.0, as listed on OpenML.
The same idea as the main pipeline (scaling + class-weighted models,
held-out precision/recall/F1/PR-AUC) is repeated on real benchmark data.
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from generate_data import SEED
from train import evaluate

ROOT = Path(__file__).resolve().parent.parent


def main():
    """Download (or load cached) benchmark and evaluate two models."""
    data = fetch_openml(data_id=1597, as_frame=True, parser="auto")
    x = data.data.apply(pd.to_numeric, errors="coerce").fillna(0)
    y = (data.target.astype(str) == "1").astype(int).to_numpy()
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=SEED, stratify=y)
    results = []
    models = {
        "Benchmark Logistic Regression (balanced)": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000,
                                       class_weight="balanced",
                                       random_state=SEED))]),
        "Benchmark Random Forest (balanced)": RandomForestClassifier(
            n_estimators=200, class_weight="balanced_subsample",
            random_state=SEED, n_jobs=-1),
    }
    for name, model in models.items():
        model.fit(x_train, y_train)
        results.append(evaluate(name, y_test, model.predict(x_test),
                                model.predict_proba(x_test)[:, 1]))
    payload = {"dataset": "OpenML creditcard (id 1597)",
               "licence": "ODC-By v1.0", "rows": int(len(y)),
               "fraud": int(y.sum()), "results": results}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "benchmark.json").write_text(
        json.dumps(payload, indent=2))
    print(pd.DataFrame(results).to_string(index=False))
    print(f"rows={len(y)} fraud={y.sum()}")


if __name__ == "__main__":
    main()
