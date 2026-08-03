"""
Integration test: does the full agent (detect -> retrieve -> explain,
looped via LangGraph) behave correctly end to end on known-good and
known-bad records? This is the test that would have caught the Day 4
bug (ML flag matching the wrong rule) if it had existed then.
"""

from graph import build_graph

NORMAL_RECORD = {
    "shipment_id": "SHP-TEST-NORMAL", "origin_country": "Malaysia",
    "destination_country": "Germany", "order_date": "2026-01-01",
    "delivery_date": "2026-01-15", "weight_kg": 25.0, "quantity": 100,
    "unit_price_usd": 15.0, "total_value_usd": 1500.0,
    "carrier": "DHL Express", "status": "delivered",
}

BAD_RECORD = {
    **NORMAL_RECORD, "shipment_id": "SHP-TEST-BAD",
    "weight_kg": 0.0, "quantity": -10,
}

ML_ONLY_RECORD = {
    **NORMAL_RECORD, "shipment_id": "SHP-TEST-ML",
    "weight_kg": 1.2, "quantity": 50,
    "unit_price_usd": 1500.0, "total_value_usd": 75000.0,
}

# Price alone is implausible (way above the $2000 plausible-range ceiling
# Rule 1.4 describes), but weight is normal -- this is genuinely a
# different pattern from ML_ONLY_RECORD above (where price and weight are
# each individually plausible, only their ratio is off).
EXTREME_PRICE_RECORD = {
    **NORMAL_RECORD, "shipment_id": "SHP-TEST-PRICE",
    "weight_kg": 25.0, "quantity": 100,
    "unit_price_usd": 9999.0, "total_value_usd": 999900.0,
}


def _run_agent(record: dict) -> dict:
    agent = build_graph()
    return agent.invoke({"record": record, "pending_flags": [], "explanations": [], "iteration": 0})


def test_normal_record_has_no_issues():
    result = _run_agent(NORMAL_RECORD)
    assert result["explanations"] == []


def test_bad_record_flags_all_expected_issues():
    result = _run_agent(BAD_RECORD)
    flag_types = {e["flag_type"] for e in result["explanations"]}
    assert flag_types == {"zero_weight", "negative_quantity", "total_value_mismatch"}


def test_bad_record_explanations_reference_correct_rules():
    result = _run_agent(BAD_RECORD)
    matched_rules = {e["flag_type"]: e["matched_rule"] for e in result["explanations"]}
    assert matched_rules["zero_weight"] == "Rule 1.1"
    assert matched_rules["negative_quantity"] == "Rule 1.2"
    assert matched_rules["total_value_mismatch"] == "Rule 2.3"


def test_ml_flagged_record_matches_correct_rule():
    """
    Regression test for the Day 4 bug specifically: the ML-detected
    unusual_price_weight_ratio flag must match Rule 1.5 (the rule written to
    describe it), not an unrelated rule that happens to share a keyword.
    """
    result = _run_agent(ML_ONLY_RECORD)
    flag_types = {e["flag_type"]: e["matched_rule"] for e in result["explanations"]}
    assert "unusual_price_weight_ratio" in flag_types
    assert flag_types["unusual_price_weight_ratio"] == "Rule 1.5"


def test_extreme_price_record_matches_rule_1_4():
    """
    Regression test for a real gap found while building a demo file: every
    ML flag used to route to the same query text regardless of what
    actually triggered it, so Rule 1.4 was never reachable even though it
    exists in the corpus. Fixed by distinguishing "price alone is
    implausible" from "price/weight ratio is off" using the same range
    Rule 1.4 itself describes. This record's price is absurd on its own
    (weight is normal), so it should route to Rule 1.4, not 1.5.
    """
    result = _run_agent(EXTREME_PRICE_RECORD)
    flag_types = {e["flag_type"]: e["matched_rule"] for e in result["explanations"]}
    assert "extreme_price_outlier" in flag_types
    assert flag_types["extreme_price_outlier"] == "Rule 1.4"
