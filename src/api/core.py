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
from explain import generate_explanation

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

SUGGESTION_THRESHOLD = 0.5  # tested against realistic abbreviations (ship_id, wt_kg, dest, qty)
                            # before picking this value -- see README for the actual test scores


def _normalize_col(s: str) -> str:
    return s.lower().replace("_", "").replace(" ", "")


def _column_similarity(a: str, b: str) -> float:
    import difflib
    na, nb = _normalize_col(a), _normalize_col(b)
    ratio = difflib.SequenceMatcher(None, na, nb).ratio()
    # A short abbreviation (dest, qty, wt) that's a clean prefix/substring of
    # the full name scores badly on pure sequence-ratio due to the length
    # difference alone -- boost it, but only if both sides are long enough
    # to not be a coincidental match on something like "id".
    if len(na) >= 3 and len(nb) >= 3 and (na in nb or nb in na):
        ratio = max(ratio, 0.75)
    return ratio


def suggest_column_mapping(missing_columns: list[str], unexpected_columns: list[str]) -> dict:
    """
    Greedy one-to-one suggestion: score every (unexpected, missing) pair,
    assign highest-scoring pairs first, skip a column once it's been used.
    Only pairs scoring >= SUGGESTION_THRESHOLD are suggested at all -- a
    low-confidence guess is worse than admitting "I don't know", the same
    principle as the Corrective RAG confidence check.
    """
    pairs = []
    for missing in missing_columns:
        for unexpected in unexpected_columns:
            score = _column_similarity(unexpected, missing)
            if score >= SUGGESTION_THRESHOLD:
                pairs.append((score, unexpected, missing))
    pairs.sort(key=lambda p: -p[0])

    suggested_mapping = {}
    used_unexpected, used_missing = set(), set()
    for score, unexpected, missing in pairs:
        if unexpected in used_unexpected or missing in used_missing:
            continue
        suggested_mapping[unexpected] = missing
        used_unexpected.add(unexpected)
        used_missing.add(missing)

    unmapped_missing = [c for c in missing_columns if c not in used_missing]
    unmapped_unexpected = [c for c in unexpected_columns if c not in used_unexpected]

    return {
        "suggested_mapping": suggested_mapping,
        "unmapped_missing": unmapped_missing,
        "unmapped_unexpected": unmapped_unexpected,
    }


def check_records_batch(records: list[dict]) -> list[dict]:
    """
    Runs check_record for a list of records, one row at a time. A single
    bad row (e.g. a non-numeric weight due to a data entry error in the
    CSV itself) is caught and reported per-row, rather than crashing the
    whole batch -- ironic to have a data-quality tool that can't survive
    bad data in its own input.

    IMPORTANT: duplicate shipment_id detection is added as a SEPARATE
    pass after the per-row loop, not inside check_record. This was a
    real gap found while testing: check_record processes one record at
    a time (via the agent -> detectors.detect_flags -> a 1-row
    dataframe), so a duplicate ID can never be found by comparing a
    single row against itself. Cross-row checks like this fundamentally
    need the whole batch in view at once, the same way the ORIGINAL
    deterministic_checks.py evaluation (Day 2, over the full labeled
    dataset) could catch duplicates but a live one-record-at-a-time
    check never could.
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

    # --- Cross-row duplicate ID pass ---
    id_counts = {}
    for record in records:
        sid = record.get("shipment_id")
        id_counts[sid] = id_counts.get(sid, 0) + 1

    duplicate_query = "two records share the same shipment id"
    duplicate_rule_result = _retriever.retrieve_with_corrective_check(duplicate_query, top_k=1)
    duplicate_rule = duplicate_rule_result["results"][0] if duplicate_rule_result["confident"] else None

    for i, record in enumerate(records):
        sid = record.get("shipment_id")
        if id_counts.get(sid, 0) > 1 and results[i].get("issues_found") is not None:
            already_flagged = any(e["flag_type"] == "duplicate_shipment_id" for e in results[i]["explanations"])
            if not already_flagged:
                flag = {"type": "duplicate_shipment_id", "source": "deterministic",
                         "detail": "shipment_id appears elsewhere in this upload"}
                explanation_text = generate_explanation(flag, duplicate_rule, record)
                results[i]["explanations"].append({
                    "flag_type": "duplicate_shipment_id",
                    "source": "deterministic",
                    "matched_rule": duplicate_rule["rule_ref"] if duplicate_rule else None,
                    "explanation": explanation_text,
                })
                results[i]["issues_found"] += 1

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


def get_random_record(flagged: bool | None = None) -> dict:
    """
    Returns a real record from the generated dataset, picked at random.
    flagged=True  -> only rows with an injected anomaly (is_anomaly == True)
    flagged=False -> only clean rows (is_anomaly == False)
    flagged=None  -> any row

    Ground-truth columns (is_anomaly, anomaly_type) are used only to
    FILTER which row gets picked -- they are stripped from the returned
    record, since the whole point is to demo the detector actually
    figuring this out, not to hand it the answer.
    """
    import random
    import pandas as pd

    df = pd.read_csv(str(Path(__file__).parent.parent.parent / "data" / "shipment_records.csv"))

    if flagged is True:
        candidates = df[df["is_anomaly"] == True]
    elif flagged is False:
        candidates = df[df["is_anomaly"] == False]
    else:
        candidates = df

    if len(candidates) == 0:
        candidates = df  # fallback if the filter somehow matches nothing

    row = candidates.sample(n=1).iloc[0]
    record = row[REQUIRED_COLUMNS].to_dict()
    record = {k: (None if pd.isna(v) else v) for k, v in record.items()}
    return record
