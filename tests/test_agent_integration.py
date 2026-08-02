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
    statistical_outlier flag must match Rule 1.5 (the rule written to
    describe it), not an unrelated rule that happens to share a keyword.
    """
    result = _run_agent(ML_ONLY_RECORD)
    flag_types = {e["flag_type"]: e["matched_rule"] for e in result["explanations"]}
    assert "statistical_outlier" in flag_types
    assert flag_types["statistical_outlier"] == "Rule 1.5"
