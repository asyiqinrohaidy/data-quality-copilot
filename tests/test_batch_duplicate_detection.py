"""
Regression test for a real bug found while testing the CSV upload
feature: check_record processes one record at a time, so a duplicate
shipment_id can never be found by checking a single row in isolation --
duplicate detection needs the whole batch in view at once. Fixed by
adding a separate cross-row pass in check_records_batch(). This test
would have caught that gap before it reached a demo.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src" / "api"))

from core import check_records_batch

BASE_RECORD = {
    "origin_country": "Malaysia", "destination_country": "Germany",
    "order_date": "2026-01-01", "delivery_date": "2026-01-15",
    "weight_kg": 25.0, "quantity": 100, "unit_price_usd": 15.0,
    "total_value_usd": 1500.0, "carrier": "DHL Express", "status": "delivered",
}


def test_duplicate_id_caught_across_batch_rows():
    records = [
        {**BASE_RECORD, "shipment_id": "SHP-DUPTEST-001"},
        {**BASE_RECORD, "shipment_id": "SHP-DUPTEST-002"},  # unique, should stay clean
        {**BASE_RECORD, "shipment_id": "SHP-DUPTEST-001"},  # duplicate of row 0
    ]

    results = check_records_batch(records)

    flag_types_per_row = [
        {e["flag_type"] for e in r["explanations"]} for r in results
    ]

    assert "duplicate_shipment_id" in flag_types_per_row[0], "first occurrence of the duplicate ID was not flagged"
    assert "duplicate_shipment_id" not in flag_types_per_row[1], "the genuinely unique row was incorrectly flagged"
    assert "duplicate_shipment_id" in flag_types_per_row[2], "second occurrence of the duplicate ID was not flagged"


def test_no_false_positive_when_all_ids_unique():
    records = [
        {**BASE_RECORD, "shipment_id": "SHP-UNIQUE-001"},
        {**BASE_RECORD, "shipment_id": "SHP-UNIQUE-002"},
        {**BASE_RECORD, "shipment_id": "SHP-UNIQUE-003"},
    ]

    results = check_records_batch(records)

    for r in results:
        flag_types = {e["flag_type"] for e in r["explanations"]}
        assert "duplicate_shipment_id" not in flag_types
