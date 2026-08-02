"""
Shared logic used by BOTH the REST and GraphQL layers.

IMPORTANT: this does NOT reimplement the flag-processing loop. That loop
already exists once, canonically, in agent/graph.py's LangGraph agent.
An earlier draft of this file duplicated that loop a second time here
(on top of it already existing in mcp_server/server.py) -- three copies
of the same logic is exactly the kind of inconsistency that falls apart
under questioning, so this was corrected before shipping: REST, GraphQL,
and MCP (server.py, also refactored) all call into the ONE LangGraph
agent instead of each having their own copy.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "agent"))
sys.path.insert(0, str(Path(__file__).parent.parent / "rag"))

from graph import build_graph
from chunk_rules import chunk_rule_documents
from hybrid_retrieval import HybridRuleRetriever

_RULES_DIR = str(Path(__file__).parent.parent.parent / "data" / "rules")
_chunks = chunk_rule_documents(_RULES_DIR)
_retriever = HybridRuleRetriever(_chunks)  # used directly only by retrieve_rule/list_rules, not the flag loop
_agent = build_graph()


def check_record(record: dict) -> dict:
    result = _agent.invoke({"record": record, "pending_flags": [], "explanations": [], "iteration": 0})
    return {
        "record_id": record.get("shipment_id"),
        "issues_found": len(result["explanations"]),
        "explanations": result["explanations"],
    }


REQUIRED_COLUMNS = [
    "shipment_id", "origin_country", "destination_country", "order_date",
    "delivery_date", "weight_kg", "quantity", "unit_price_usd",
    "total_value_usd", "carrier", "status",
]


def check_records_batch(records: list[dict]) -> list[dict]:
    """
    Runs check_record for a list of records, one row at a time. A single
    bad row (e.g. a non-numeric weight due to a data entry error in the
    CSV itself) is caught and reported per-row, rather than crashing the
    whole batch -- ironic to have a data-quality tool that can't survive
    bad data in its own input.
    """
    results = []
    for i, record in enumerate(records):
        try:
            results.append(check_record(record))
        except Exception as e:
            results.append({
                "record_id": record.get("shipment_id", f"row_{i}"),
                "issues_found": None,
                "explanations": [],
                "row_error": f"Could not process this row: {e}",
            })
    return results


def retrieve_rule(query: str) -> dict:
    result = _retriever.retrieve_with_corrective_check(query, top_k=3)
    return {
        "confident": result["confident"],
        "message": result["message"],
        "matches": [
            {"rule_ref": r["rule_ref"], "title": r["title"], "score": round(r["score"], 3)}
            for r in result["results"]
        ],
    }


def list_rules() -> list[dict]:
    return [{"rule_ref": c["rule_ref"], "title": c["title"], "source_file": c["source_file"]} for c in _chunks]
