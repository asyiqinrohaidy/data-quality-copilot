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
            # The model just says "this is unusual" -- it doesn't say WHY.
            # Distinguish the two patterns it was trained to catch using the
            # same plausible-range logic Rule 1.4 itself describes: if the
            # unit price alone is outside a normal commercial range, that's
            # an extreme_price_outlier (matches Rule 1.4). Otherwise, the
            # price is individually plausible, so the anomaly must be the
            # price/weight RATIO -- unusual_price_weight_ratio (Rule 1.5).
            # Without this, every ML flag was routed to Rule 1.5 by default,
            # which meant Rule 1.4 was never actually reachable in practice
            # even though it exists in the corpus -- found while building a
            # demo file meant to exercise every rule.
            PLAUSIBLE_PRICE_MIN, PLAUSIBLE_PRICE_MAX = 0.10, 2000.0
            unit_price = record.get("unit_price_usd", 0)
            if not (PLAUSIBLE_PRICE_MIN <= unit_price <= PLAUSIBLE_PRICE_MAX):
                ml_flag_type = "extreme_price_outlier"
                ml_detail = f"unit_price_usd ({unit_price}) is outside a plausible commercial range; Isolation Forest anomaly score {score:.3f}"
            else:
                ml_flag_type = "unusual_price_weight_ratio"
                ml_detail = f"price/weight combination is statistically unusual though individually plausible; Isolation Forest anomaly score {score:.3f}"

            flags.append({
                "type": ml_flag_type,
                "source": "ml",
                "detail": ml_detail,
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
