"""
Retrieval evaluation: does the hybrid retriever return the CORRECT rule
as its top result, across a range of query phrasings? Includes a
semantic-only baseline for comparison, and a deliberately irrelevant
query to confirm the Corrective RAG threshold check actually fires
rather than silently forcing a weak match.
"""

import sys
sys.path.insert(0, "src/rag")

from chunk_rules import chunk_rule_documents
from hybrid_retrieval import HybridRuleRetriever, SEMANTIC_WEIGHT, BM25_WEIGHT

# (query, expected_rule_ref) -- phrasing deliberately varies from the rule
# text itself, since a retriever that only matches exact wording isn't
# actually useful.
TEST_QUERIES = [
    ("this package has 0kg weight, is that valid?", "Rule 1.1"),
    ("can quantity be a negative number?", "Rule 1.2"),
    ("record has no destination country filled in", "Rule 1.3"),
    ("the unit price looks way too high for this item", "Rule 1.4"),
    ("delivery date is earlier than the order date", "Rule 2.1"),
    ("two records have the exact same shipment id", "Rule 2.2"),
    ("total value doesn't match quantity times price", "Rule 2.3"),
]

# Deliberately irrelevant -- nothing in the corpus should confidently answer this
IRRELEVANT_QUERY = "what's the weather forecast for the delivery route tomorrow?"


def semantic_only_top_result(retriever: HybridRuleRetriever, query: str) -> dict:
    """Baseline: rank by TF-IDF cosine similarity alone, no BM25."""
    semantic = retriever._semantic_scores(query)
    top_idx = semantic.argmax()
    return retriever.chunks[top_idx]


def run_evaluation():
    chunks = chunk_rule_documents("data/rules")
    retriever = HybridRuleRetriever(chunks)

    hybrid_correct = 0
    semantic_only_correct = 0

    print(f"Testing {len(TEST_QUERIES)} queries (hybrid weighting: "
          f"{SEMANTIC_WEIGHT} semantic / {BM25_WEIGHT} BM25)\n")

    for query, expected_ref in TEST_QUERIES:
        hybrid_top = retriever.retrieve(query, top_k=1)[0]
        semantic_top = semantic_only_top_result(retriever, query)

        hybrid_ok = hybrid_top["rule_ref"] == expected_ref
        semantic_ok = semantic_top["rule_ref"] == expected_ref
        hybrid_correct += hybrid_ok
        semantic_only_correct += semantic_ok

        status = "OK " if hybrid_ok else "MISS"
        print(f"[{status}] \"{query}\"")
        print(f"       expected={expected_ref}  hybrid_got={hybrid_top['rule_ref']} "
              f"(score={hybrid_top['score']:.3f})  semantic_only_got={semantic_top['rule_ref']}")

    print(f"\nHybrid accuracy:        {hybrid_correct}/{len(TEST_QUERIES)}")
    print(f"Semantic-only accuracy: {semantic_only_correct}/{len(TEST_QUERIES)}")

    print("\n--- Corrective RAG check on an irrelevant query ---")
    result = retriever.retrieve_with_corrective_check(IRRELEVANT_QUERY)
    print(f"Query: \"{IRRELEVANT_QUERY}\"")
    print(f"Confident: {result['confident']}")
    if not result["confident"]:
        print(f"Message returned to user: {result['message']}")
    else:
        print("WARNING: corrective check did not fire on an irrelevant query -- threshold too low")


if __name__ == "__main__":
    run_evaluation()
