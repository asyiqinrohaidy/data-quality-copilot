"""
Synthetic shipment/inventory dataset generator for the Data Quality Copilot.

Design notes (worth remembering for the interview):
- Ground truth columns (is_anomaly, anomaly_type) exist ONLY for evaluation.
  They must be dropped before feeding data to the Isolation Forest, since
  Isolation Forest is unsupervised -- it should never see the label.
- Anomalies are injected at a known rate (ANOMALY_RATE) so precision/recall
  can be computed honestly, the same way you benchmarked SOP Assistant's
  87.5% vs 75% instead of eyeballing "it looks better".
- Seed fixed at 42 for reproducibility (same convention as your Defect
  Detector project).
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

SEED = 42
N_RECORDS = 600
ANOMALY_RATE = 0.08  # ~8% of records get an injected anomaly

rng = np.random.default_rng(SEED)

ORIGINS = ["Malaysia", "Singapore", "Vietnam", "China", "Germany", "USA", "Netherlands"]
DESTINATIONS = ["Germany", "USA", "Netherlands", "UK", "Japan", "Australia", "UAE"]
CARRIERS = ["DHL Express", "DHL Freight", "DHL eCommerce"]
STATUSES = ["delivered", "in_transit", "delayed", "returned"]

ANOMALY_TYPES = [
    "zero_weight",
    "negative_quantity",
    "delivery_before_order",
    "extreme_price_outlier",
    "duplicate_shipment_id",
    "missing_destination",
    "total_value_mismatch",
    "unusual_price_weight_ratio",
]


def make_base_record(shipment_id: int) -> dict:
    """A normal, valid shipment record."""
    order_date = datetime(2026, 1, 1) + timedelta(days=int(rng.integers(0, 200)))
    transit_days = int(rng.integers(2, 21))
    delivery_date = order_date + timedelta(days=transit_days)

    weight_kg = round(float(rng.gamma(shape=2.0, scale=15.0)) + 0.5, 2)  # realistic right-skew
    quantity = int(rng.integers(1, 500))
    unit_price_usd = round(float(rng.gamma(shape=2.0, scale=8.0)) + 0.5, 2)
    total_value_usd = round(quantity * unit_price_usd, 2)

    return {
        "shipment_id": f"SHP-{shipment_id:06d}",
        "origin_country": rng.choice(ORIGINS),
        "destination_country": rng.choice(DESTINATIONS),
        "order_date": order_date.strftime("%Y-%m-%d"),
        "delivery_date": delivery_date.strftime("%Y-%m-%d"),
        "weight_kg": weight_kg,
        "quantity": quantity,
        "unit_price_usd": unit_price_usd,
        "total_value_usd": total_value_usd,
        "carrier": rng.choice(CARRIERS),
        "status": rng.choice(STATUSES, p=[0.7, 0.15, 0.1, 0.05]),
        "is_anomaly": False,
        "anomaly_type": None,
    }


def inject_anomaly(record: dict, anomaly_type: str, all_ids: list) -> dict:
    """Mutate a valid record into a specific, labeled anomaly type."""
    record = record.copy()
    record["is_anomaly"] = True
    record["anomaly_type"] = anomaly_type

    if anomaly_type == "zero_weight":
        record["weight_kg"] = 0.0

    elif anomaly_type == "negative_quantity":
        record["quantity"] = -int(rng.integers(1, 50))
        record["total_value_usd"] = round(record["quantity"] * record["unit_price_usd"], 2)

    elif anomaly_type == "delivery_before_order":
        order_date = datetime.strptime(record["order_date"], "%Y-%m-%d")
        bad_delivery = order_date - timedelta(days=int(rng.integers(1, 10)))
        record["delivery_date"] = bad_delivery.strftime("%Y-%m-%d")

    elif anomaly_type == "extreme_price_outlier":
        # Either absurdly high or absurdly low unit price
        record["unit_price_usd"] = round(float(rng.choice([0.01, rng.uniform(5000, 20000)])), 2)
        record["total_value_usd"] = round(record["quantity"] * record["unit_price_usd"], 2)

    elif anomaly_type == "duplicate_shipment_id":
        if all_ids:
            record["shipment_id"] = rng.choice(all_ids)

    elif anomaly_type == "missing_destination":
        record["destination_country"] = None

    elif anomaly_type == "total_value_mismatch":
        # total_value_usd doesn't match quantity * unit_price -- a data entry error
        record["total_value_usd"] = round(record["total_value_usd"] * float(rng.uniform(2.0, 5.0)), 2)

    elif anomaly_type == "unusual_price_weight_ratio":
        # Genuinely multivariate/contextual: weight and price are each
        # individually plausible, but their COMBINATION is inconsistent
        # with typical freight density -- no single field crosses a fixed
        # threshold, so there's no hard rule to check. This is the case
        # Isolation Forest is actually suited for.
        if rng.random() < 0.5:
            # very light item priced as if very heavy/valuable
            record["weight_kg"] = round(float(rng.uniform(0.5, 2.0)), 2)
            record["unit_price_usd"] = round(float(rng.uniform(800, 2000)), 2)
        else:
            # very heavy item priced as if nearly worthless
            record["weight_kg"] = round(float(rng.uniform(80, 150)), 2)
            record["unit_price_usd"] = round(float(rng.uniform(0.5, 2.0)), 2)
        record["total_value_usd"] = round(record["quantity"] * record["unit_price_usd"], 2)

    return record


def generate_dataset() -> pd.DataFrame:
    records = []
    n_anomalies = int(N_RECORDS * ANOMALY_RATE)

    # Generate all base (valid) records first
    for i in range(1, N_RECORDS + 1):
        records.append(make_base_record(i))

    all_ids = [r["shipment_id"] for r in records]

    # Pick which records become anomalies, and which anomaly type each gets
    anomaly_indices = rng.choice(len(records), size=n_anomalies, replace=False)
    anomaly_type_assignment = rng.choice(ANOMALY_TYPES, size=n_anomalies, replace=True)

    for idx, atype in zip(anomaly_indices, anomaly_type_assignment):
        records[idx] = inject_anomaly(records[idx], atype, all_ids)

    df = pd.DataFrame(records)
    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_path = "data/shipment_records.csv"
    df.to_csv(out_path, index=False)

    print(f"Generated {len(df)} records -> {out_path}")
    print(f"Injected anomalies: {df['is_anomaly'].sum()} ({df['is_anomaly'].mean()*100:.1f}%)")
    print("\nAnomaly type breakdown:")
    print(df[df["is_anomaly"]]["anomaly_type"].value_counts())
