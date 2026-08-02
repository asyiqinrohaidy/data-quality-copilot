"""
Runs both detection layers against a SINGLE record (not a whole dataframe)
-- this is what the agent calls per-record at inference time, as opposed
to train_anomaly_detector.py / deterministic_checks.py which operate on
the full labeled dataset for training and evaluation.
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from deterministic_checks import run_deterministic_checks
from train_anomaly_detector import engineer_features as ml_engineer_features

MODEL_PATH = str(Path(__file__).parent.parent / "anomaly_model.joblib")


def detect_flags(record: dict) -> list[dict]:
    """
    Returns a list of flags: [{"type": str, "source": "deterministic"|"ml",
    "detail": str}, ...]. Empty list means the record passed all checks.
    """
    flags = []
    df = pd.DataFrame([record])

    # --- Deterministic layer ---
    df_det = run_deterministic_checks(df)
    row = df_det.iloc[0]

    deterministic_map = {
        "flagged_zero_weight": ("zero_weight", "weight_kg is 0 or negative"),
        "flagged_negative_quantity": ("negative_quantity", "quantity is negative"),
        "flagged_missing_destination": ("missing_destination", "destination_country is missing"),
        "flagged_delivery_before_order": ("delivery_before_order", "delivery_date is before order_date"),
        "flagged_total_value_mismatch": ("total_value_mismatch", "total_value_usd does not equal quantity x unit_price_usd"),
        "flagged_duplicate_id": ("duplicate_shipment_id", "shipment_id appears elsewhere in the dataset"),
    }
    for col, (flag_type, detail) in deterministic_map.items():
        if row.get(col, False):
            flags.append({"type": flag_type, "source": "deterministic", "detail": detail})

    # --- ML layer (Isolation Forest) ---
    try:
        bundle = joblib.load(MODEL_PATH)
        model, feature_cols = bundle["model"], bundle["features"]

        df_ml = ml_engineer_features(df)
        X = df_ml[feature_cols].values
        prediction = model.predict(X)[0]  # -1 = anomaly, 1 = normal
        score = model.decision_function(X)[0]

        if prediction == -1:
            flags.append({
                "type": "statistical_outlier",
                "source": "ml",
                "detail": f"Isolation Forest anomaly score {score:.3f} (lower = more anomalous)",
            })
    except FileNotFoundError:
        pass  # model not trained yet -- ML layer skipped, not a hard failure

    return flags


if __name__ == "__main__":
    normal_record = {
        "shipment_id": "SHP-TEST-001", "origin_country": "Malaysia",
        "destination_country": "Germany", "order_date": "2026-01-01",
        "delivery_date": "2026-01-15", "weight_kg": 25.0, "quantity": 100,
        "unit_price_usd": 15.0, "total_value_usd": 1500.0,
        "carrier": "DHL Express", "status": "delivered",
    }
    bad_record = {
        **normal_record, "shipment_id": "SHP-TEST-002",
        "weight_kg": 0.0, "quantity": -10,
    }

    print("Normal record flags:", detect_flags(normal_record))
    print("Bad record flags:", detect_flags(bad_record))
