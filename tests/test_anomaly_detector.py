"""
Regression test for the Isolation Forest anomaly detector. Unlike the
deterministic checks, this does NOT assert perfection -- it's a
statistical model, so the bar is "still performs at least as well as
when I last measured it" (0.75 f1, see README Day 2), with a small
buffer for minor library-version differences across environments.

If this test ever fails, it means the model's actual performance
regressed, not "the test is too strict" -- the threshold was set from
a real measured baseline, not picked to make the test pass.
"""

import pandas as pd

from train_anomaly_detector import (
    engineer_features, train_and_predict, evaluate_predictions,
    ML_ANOMALY_TYPES,
)

MIN_ACCEPTABLE_F1 = 0.65  # measured baseline was 0.75; buffer for minor variance


def test_isolation_forest_meets_baseline_f1():
    df = pd.read_csv("data/shipment_records.csv")
    df = engineer_features(df)

    features = ["weight_kg", "quantity", "unit_price_usd", "total_value_usd", "price_per_kg"]
    n_ml_anomalies = df["anomaly_type"].isin(ML_ANOMALY_TYPES).sum()
    contamination = n_ml_anomalies / len(df)

    df["pred"], _ = train_and_predict(df, features, contamination)
    results = evaluate_predictions(df, "pred", "CI regression check")

    assert results["f1"] >= MIN_ACCEPTABLE_F1, (
        f"Anomaly detector F1 dropped to {results['f1']:.3f}, "
        f"below baseline threshold {MIN_ACCEPTABLE_F1}"
    )


def test_isolation_forest_scoped_types_match_expected():
    assert set(ML_ANOMALY_TYPES) == {"extreme_price_outlier", "unusual_price_weight_ratio"}, (
        "ML anomaly scope changed -- if intentional, update this test and the "
        "README explanation of why these 2 types (and not the others) use ML"
    )
