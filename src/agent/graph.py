"""
LangGraph agent for the Data Quality Copilot.

This is deliberately built as a LOOP, not a straight pipeline -- the graph
processes one flag at a time (retrieve its rule, generate its explanation)
and loops back until all flags for a record are processed, then finalizes.
That loop structure is what actually exercises LangGraph's orchestration
(conditional edges + state carried across iterations), the same underlying
pattern as the hand-rolled function-calling loop in the HR assistant
project (max 10 iterations there; capped at MAX_ITERATIONS here for the
same reason -- a safety bound against a runaway loop).

Graph shape:
    detect_anomalies -> [pending_flags empty?] -> finalize (END)
                      -> process_next_flag -> loop back to the same check
"""

import sys
from pathlib import Path
from typing import TypedDict

from langgraph.graph import StateGraph, END

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "rag"))

from detectors import detect_flags
from explain import generate_explanation
from chunk_rules import chunk_rule_documents
from hybrid_retrieval import HybridRuleRetriever

MAX_ITERATIONS = 10

# Build the retriever once at module load -- rule corpus doesn't change per-request
_RULES_DIR = str(Path(__file__).parent.parent.parent / "data" / "rules")
_chunks = chunk_rule_documents(_RULES_DIR)
_retriever = HybridRuleRetriever(_chunks)

# Map each flag type to the natural-language query used to retrieve its rule.
# (In a fuller version, the LLM itself would compose this query dynamically --
# a fixed map is the honest, simple version for now.)
FLAG_TO_QUERY = {
    "zero_weight": "shipment weight is zero or negative",
    "negative_quantity": "quantity field is a negative number",
    "missing_destination": "destination country is missing from the record",
    "delivery_before_order": "delivery date is earlier than the order date",
    "total_value_mismatch": "total value does not match quantity times unit price",
    "duplicate_shipment_id": "two records share the same shipment id",
    "extreme_price_outlier": "unit price is outside a plausible commercial range",
    "unusual_price_weight_ratio": "price to weight ratio inconsistent with typical freight density",
}


class AgentState(TypedDict):
    record: dict
    pending_flags: list[dict]
    explanations: list[dict]
    iteration: int


def detect_anomalies_node(state: AgentState) -> AgentState:
    flags = detect_flags(state["record"])
    return {**state, "pending_flags": flags, "explanations": [], "iteration": 0}


def process_next_flag_node(state: AgentState) -> AgentState:
    pending = state["pending_flags"].copy()
    flag = pending.pop(0)

    query = FLAG_TO_QUERY.get(flag["type"], flag["detail"])
    corrective_result = _retriever.retrieve_with_corrective_check(query, top_k=1)

    top_rule = corrective_result["results"][0] if corrective_result["confident"] else None
    explanation_text = generate_explanation(flag, top_rule, state["record"])

    new_explanation = {
        "flag_type": flag["type"],
        "source": flag["source"],
        "matched_rule": top_rule["rule_ref"] if top_rule else None,
        "explanation": explanation_text,
    }

    return {
        **state,
        "pending_flags": pending,
        "explanations": state["explanations"] + [new_explanation],
        "iteration": state["iteration"] + 1,
    }


def route_after_processing(state: AgentState) -> str:
    if not state["pending_flags"]:
        return "finalize"
    if state["iteration"] >= MAX_ITERATIONS:
        return "finalize"  # safety cap, same principle as the HR assistant's 10-iteration limit
    return "process_next_flag"


def finalize_node(state: AgentState) -> AgentState:
    return state  # no-op node; exists as a clean graph exit point


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("detect_anomalies", detect_anomalies_node)
    graph.add_node("process_next_flag", process_next_flag_node)
    graph.add_node("finalize", finalize_node)

    graph.set_entry_point("detect_anomalies")
    graph.add_conditional_edges(
        "detect_anomalies",
        lambda s: "finalize" if not s["pending_flags"] else "process_next_flag",
        {"process_next_flag": "process_next_flag", "finalize": "finalize"},
    )
    graph.add_conditional_edges(
        "process_next_flag",
        route_after_processing,
        {"process_next_flag": "process_next_flag", "finalize": "finalize"},
    )
    graph.add_edge("finalize", END)

    return graph.compile()


if __name__ == "__main__":
    agent = build_graph()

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

    for label, record in [("NORMAL", normal_record), ("BAD", bad_record)]:
        print(f"\n=== {label} record ===")
        result = agent.invoke({"record": record, "pending_flags": [], "explanations": [], "iteration": 0})
        if not result["explanations"]:
            print("No issues found.")
        for exp in result["explanations"]:
            print(f"- [{exp['flag_type']}] (matched {exp['matched_rule']})")
            print(f"  {exp['explanation']}")
