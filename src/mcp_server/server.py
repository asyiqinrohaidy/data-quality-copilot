"""
MCP server wrapping the Data Quality Copilot's tools.

Note on SDK version: as of this build, `pip install mcp` resolves to
2.0.0, where the high-level decorator-based server class is named
`MCPServer` (in `mcp.server.mcpserver`) rather than the `FastMCP` name
used in earlier 1.x releases. The usage pattern -- `@mcp.tool()` decorated
functions, `mcp.run()` to start -- is the same either way. Worth checking
the installed version rather than assuming the API from memory, since
this SDK is under active development.

Exposes 3 tools:
  - check_shipment_record: calls the LangGraph agent (Day 4) -- the ONE
    canonical place the detect -> retrieve -> explain loop lives
  - retrieve_rule: standalone hybrid retrieval + Corrective RAG check
  - list_rules: lists all rules in the corpus (for discovery)

Originally this file had its own copy of the flag-processing loop,
duplicating the LangGraph agent's logic. Corrected before shipping:
MCP now calls the same agent that Day 4 built, rather than maintaining
a second implementation that could silently drift out of sync with it.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "agent"))
sys.path.insert(0, str(Path(__file__).parent.parent / "rag"))

from mcp.server.mcpserver import MCPServer

from graph import build_graph
from chunk_rules import chunk_rule_documents
from hybrid_retrieval import HybridRuleRetriever

mcp = MCPServer(name="data-quality-copilot")

_RULES_DIR = str(Path(__file__).parent.parent.parent / "data" / "rules")
_chunks = chunk_rule_documents(_RULES_DIR)
_retriever = HybridRuleRetriever(_chunks)  # used directly only by retrieve_rule/list_rules
_agent = build_graph()


@mcp.tool()
def check_shipment_record(record: dict) -> dict:
    """
    Check a shipment record for data quality issues. Runs both
    deterministic rule checks and a trained ML anomaly detector, then
    explains each flagged issue by retrieving the relevant data-quality
    rule. Returns a list of explanations, or an empty list if the record
    passes all checks.
    """
    result = _agent.invoke({"record": record, "pending_flags": [], "explanations": [], "iteration": 0})
    return {
        "record_id": record.get("shipment_id"),
        "issues_found": len(result["explanations"]),
        "explanations": result["explanations"],
    }


@mcp.tool()
def retrieve_rule(query: str) -> dict:
    """
    Retrieve the most relevant data-quality rule for a natural-language
    query, using hybrid (keyword + semantic) search with a Corrective RAG
    confidence check. Returns confident=false if no rule scores highly
    enough to trust, rather than returning a weak, likely-wrong match.
    """
    result = _retriever.retrieve_with_corrective_check(query, top_k=3)
    return {
        "confident": result["confident"],
        "message": result["message"],
        "matches": [
            {"rule_ref": r["rule_ref"], "title": r["title"], "score": round(r["score"], 3)}
            for r in result["results"]
        ],
    }


@mcp.tool()
def list_rules() -> list[dict]:
    """List all data-quality rules currently in the corpus, for discovery."""
    return [{"rule_ref": c["rule_ref"], "title": c["title"], "source_file": c["source_file"]} for c in _chunks]


if __name__ == "__main__":
    mcp.run()
