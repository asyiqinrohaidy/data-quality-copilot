"""
Regression test for the 6 deterministic rule checks. These should always
score perfect precision/recall since they're exact conditions, not
statistical estimates -- if this ever drops below 1.0, something broke
the check logic itself, not "the model got a bit worse".
"""

import pandas as pd

from deterministic_checks import run_deterministic_checks, evaluate_deterministic_checks


def test_deterministic_checks_are_perfect():
    df = pd.read_csv("data/shipment_records.csv")
    df = run_deterministic_checks(df)
    results = evaluate_deterministic_checks(df)

    for anomaly_type, metrics in results.items():
        assert metrics["precision"] == 1.0, f"{anomaly_type} precision dropped: {metrics}"
        assert metrics["recall"] == 1.0, f"{anomaly_type} recall dropped: {metrics}"


def test_deterministic_checks_cover_all_expected_types():
    df = pd.read_csv("data/shipment_records.csv")
    results = evaluate_deterministic_checks(run_deterministic_checks(df))
    expected_types = {
        "missing_destination", "zero_weight", "negative_quantity",
        "delivery_before_order", "total_value_mismatch", "duplicate_shipment_id",
    }
    assert set(results.keys()) == expected_types
