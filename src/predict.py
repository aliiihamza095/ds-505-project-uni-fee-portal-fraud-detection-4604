"""Score a CSV of new fee payments: decision + reason per row.

Usage:
    python src/predict.py --input data/sample_transactions.csv \
        --output reports/scored_sample.csv
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from features import FEATURES, add_features
from rules import decide

ROOT = Path(__file__).resolve().parent.parent


def score_dataframe(df, bundle):
    """Add fraud_score, decision and reason columns to a copy of df."""
    model = bundle["model"]
    threshold = bundle.get("review_threshold", 0.15)
    featured = add_features(df)
    scores = model.predict_proba(featured[FEATURES])[:, 1]
    out = df.copy()
    out["fraud_score"] = scores.round(4)
    decisions = [decide(s, row, review_threshold=threshold)
                 for s, (_, row) in zip(scores, df.iterrows())]
    out["decision"] = [d for d, _ in decisions]
    out["reason"] = [r for _, r in decisions]
    return out


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    bundle = joblib.load(ROOT / "models" / "fraud_model.joblib")
    df = pd.read_csv(args.input)
    scored = score_dataframe(df, bundle)
    scored.to_csv(args.output, index=False)
    print(scored["decision"].value_counts().to_string())
    print(f"wrote {len(scored)} rows to {args.output}")


if __name__ == "__main__":
    main()
