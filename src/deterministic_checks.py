"""
Deterministic (rule-based) checks for structural anomalies.

These catch anomaly types that are not "statistically unusual" in a numeric
sense -- they're straightforward referential/structural violations. Using
Isolation Forest for these would be the wrong tool: a duplicate shipment_id
isn't an outlier in feature space, it's a hard constraint violation, and a
simple check catches it with 100% precision and recall for free. Save the
ML model's capacity for genuinely ambiguous numeric outliers instead.

Covers: Rule 1.1 (zero weight), Rule 1.2 (negative quantity), Rule 1.3
(missing destination), Rule 2.1 (delivery before order), Rule 2.2
(duplicate shipment_id), Rule 2.3 (total value mismatch).

Everything here has a fixed, known threshold -- "greater than 0",
"non-negative", "date A before date B", "matches within tolerance". None
of that needs a trained model; a trained model would just be rediscovering
a rule I already know. The ML layer (train_anomaly_detector.py) is
reserved for anomalies that do NOT have a fixed threshold -- see
unusual_price_weight_ratio, which is contextual/multivariate rather than
a hard rule.
"""

import pandas as pd


def run_deterministic_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Returns a copy of df with one flag column per deterministic rule."""
    df = df.copy()

    # Explicit format, not inferred: the dataset generator always writes
    # ISO format (YYYY-MM-DD). Letting pandas guess is fragile -- if a
    # date column ever gets reformatted by something like Excel (which
    # silently converts date-like CSV columns to the local date format
    # on save), pandas can end up guessing a different format per row
    # instead of failing clearly. Pinning the format here means a
    # mismatch raises immediately and obviously, rather than silently
    # misparsing some rows.
    order_date = pd.to_datetime(df["order_date"], format="%Y-%m-%d")
    delivery_date = pd.to_datetime(df["delivery_date"], format="%Y-%m-%d")

    df["flagged_duplicate_id"] = df["shipment_id"].duplicated(keep=False)
    df["flagged_missing_destination"] = df["destination_country"].isna()
    df["flagged_zero_weight"] = df["weight_kg"] <= 0
    df["flagged_negative_quantity"] = df["quantity"] < 0
    df["flagged_delivery_before_order"] = delivery_date < order_date
    df["flagged_total_value_mismatch"] = (
        (df["total_value_usd"] - df["quantity"] * df["unit_price_usd"]).abs() > 1.0
    )

    df["flagged_any_deterministic"] = (
        df["flagged_duplicate_id"] | df["flagged_missing_destination"]
        | df["flagged_zero_weight"] | df["flagged_negative_quantity"]
        | df["flagged_delivery_before_order"] | df["flagged_total_value_mismatch"]
    )

    return df


def evaluate_deterministic_checks(df: pd.DataFrame) -> dict:
    """
    Honest evaluation against ground truth, split by the two anomaly types
    these checks are actually responsible for.
    """
    results = {}

    # --- straightforward one-row-one-violation checks ---
    simple_checks = [
        ("flagged_missing_destination", "missing_destination"),
        ("flagged_zero_weight", "zero_weight"),
        ("flagged_negative_quantity", "negative_quantity"),
        ("flagged_delivery_before_order", "delivery_before_order"),
        ("flagged_total_value_mismatch", "total_value_mismatch"),
    ]
    for check_col, anomaly_type in simple_checks:
        tp = ((df[check_col]) & (df["anomaly_type"] == anomaly_type)).sum()
        fp = ((df[check_col]) & (df["anomaly_type"] != anomaly_type)).sum()
        actual = (df["anomaly_type"] == anomaly_type).sum()
        fn = actual - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / actual if actual else 0.0
        results[anomaly_type] = {
            "true_positive": int(tp), "false_positive": int(fp), "false_negative": int(fn),
            "precision": round(precision, 3), "recall": round(recall, 3),
        }

    # --- duplicate_shipment_id: BOTH rows sharing an injected-duplicate ID
    # are legitimately ambiguous, not just the one I labeled as the anomaly.
    # A naive per-row precision check wrongly penalizes flagging the
    # "innocent" twin -- flagging both is the correct behavior (Rule 2.2:
    # let a human decide which record, if either, is authoritative), so
    # both rows sharing that ID count as a correct flag, not a false one.
    dup_anomaly_ids = set(df.loc[df["anomaly_type"] == "duplicate_shipment_id", "shipment_id"])
    is_part_of_dup_pair = df["shipment_id"].isin(dup_anomaly_ids)

    tp = (df["flagged_duplicate_id"] & is_part_of_dup_pair).sum()
    fp = (df["flagged_duplicate_id"] & ~is_part_of_dup_pair).sum()
    actual_rows_involved = is_part_of_dup_pair.sum()  # both rows per pair, by design
    fn = actual_rows_involved - tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / actual_rows_involved if actual_rows_involved else 0.0
    results["duplicate_shipment_id"] = {
        "true_positive": int(tp), "false_positive": int(fp), "false_negative": int(fn),
        "precision": round(precision, 3), "recall": round(recall, 3),
        "note": "both rows sharing a duplicated ID count as correctly flagged",
    }

    return results


if __name__ == "__main__":
    df = pd.read_csv("data/shipment_records.csv")
    df = run_deterministic_checks(df)

    results = evaluate_deterministic_checks(df)
    print("Deterministic check evaluation (structural anomalies):\n")
    for anomaly_type, metrics in results.items():
        print(f"{anomaly_type}: {metrics}")
