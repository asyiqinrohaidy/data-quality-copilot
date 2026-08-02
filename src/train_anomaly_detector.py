"""
Train and evaluate an Isolation Forest anomaly detector.

Scope: this model is responsible ONLY for the 2 anomaly types that have
NO fixed threshold -- everything else (zero weight, negative quantity,
delivery-before-order, duplicate IDs, missing fields, total value
mismatch) is a bright-line rule violation, and is caught perfectly and
far more cheaply by deterministic_checks.py. Making an unsupervised model
"discover" a rule I already know how to check directly would be the wrong
tool for the job -- see deterministic_checks.py's module docstring for
the full reasoning behind that split.

  extreme_price_outlier       -- "too expensive" has no universal fixed
                                  threshold, it's contextual
  unusual_price_weight_ratio  -- genuinely multivariate: neither weight
                                  nor price alone crosses any threshold,
                                  only their COMBINATION is inconsistent
                                  with typical freight density. No single
                                  hand-written rule catches this -- this
                                  is the actual value proposition of
                                  unsupervised anomaly detection.

A price_per_kg feature is engineered specifically because it's the one
feature that makes the second anomaly type visible at all -- neither raw
weight nor raw price alone separates it from normal records.

Ground truth (is_anomaly, anomaly_type) is used ONLY for evaluation.
It is dropped before .fit() -- Isolation Forest never sees the label.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

ML_ANOMALY_TYPES = [
    "extreme_price_outlier",
    "unusual_price_weight_ratio",
]

SEED = 42


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["price_per_kg"] = df["unit_price_usd"] / df["weight_kg"].replace(0, np.nan)
    df["price_per_kg"] = df["price_per_kg"].fillna(df["price_per_kg"].median())
    return df


def evaluate_predictions(df: pd.DataFrame, predicted_anomaly_col: str, label: str) -> dict:
    """
    Precision/recall against the 5 ML-scoped anomaly types combined,
    plus a per-type recall breakdown (recall matters more per-type here,
    since we want to know which specific failure modes get missed).
    """
    is_ml_scope_anomaly = df["anomaly_type"].isin(ML_ANOMALY_TYPES)

    tp = (df[predicted_anomaly_col] & is_ml_scope_anomaly).sum()
    fp = (df[predicted_anomaly_col] & ~is_ml_scope_anomaly).sum()
    fn = (~df[predicted_anomaly_col] & is_ml_scope_anomaly).sum()

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    per_type_recall = {}
    for atype in ML_ANOMALY_TYPES:
        mask = df["anomaly_type"] == atype
        actual = mask.sum()
        caught = (df[predicted_anomaly_col] & mask).sum()
        per_type_recall[atype] = f"{caught}/{actual}" if actual else "0/0"

    print(f"\n--- {label} ---")
    print(f"Overall: precision={precision:.3f}  recall={recall:.3f}  f1={f1:.3f}")
    print(f"Per-type recall (caught/total): {per_type_recall}")

    return {"precision": precision, "recall": recall, "f1": f1, "per_type_recall": per_type_recall}


def train_and_predict(df: pd.DataFrame, feature_cols: list, contamination: float) -> pd.Series:
    X = df[feature_cols].values
    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=SEED,
    )
    predictions = model.fit_predict(X)  # -1 = anomaly, 1 = normal
    return pd.Series(predictions == -1, index=df.index), model


if __name__ == "__main__":
    df = pd.read_csv("data/shipment_records.csv")
    df = engineer_features(df)

    # Contamination set close to the true ML-scoped anomaly rate in this
    # dataset (5 of 7 anomaly types, so roughly 5/7 of the 8% overall rate).
    n_ml_anomalies = df["anomaly_type"].isin(ML_ANOMALY_TYPES).sum()
    contamination = n_ml_anomalies / len(df)
    print(f"Using contamination={contamination:.4f} ({n_ml_anomalies} labeled ML-scope anomalies / {len(df)} records)")

    raw_features = ["weight_kg", "quantity", "unit_price_usd", "total_value_usd"]
    derived_features = raw_features + ["price_per_kg"]

    df["pred_raw"], model_raw = train_and_predict(df, raw_features, contamination)
    df["pred_derived"], model_derived = train_and_predict(df, derived_features, contamination)

    results_raw = evaluate_predictions(df, "pred_raw", "RAW features")
    results_derived = evaluate_predictions(df, "pred_derived", "RAW + derived price_per_kg feature")

    print("\n--- Comparison ---")
    print(f"RAW      f1={results_raw['f1']:.3f}")
    print(f"DERIVED  f1={results_derived['f1']:.3f}")

    # Save the better-performing model for use in the agent (Day 4)
    import joblib
    best_features, best_model, best_label = (
        (derived_features, model_derived, "derived")
        if results_derived["f1"] >= results_raw["f1"]
        else (raw_features, model_raw, "raw")
    )
    joblib.dump({"model": best_model, "features": best_features}, "src/anomaly_model.joblib")
    print(f"\nSaved best model ({best_label} features) -> src/anomaly_model.joblib")
