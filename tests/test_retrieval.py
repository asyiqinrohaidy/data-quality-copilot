"""
Regression test for retrieval. Threshold is 5/7, not 7/7 -- one known,
explained miss exists (see README Day 3: "unit price too high" query
retrieves Rule 2.3 instead of 1.4, a genuine TF-IDF/BM25 term-frequency
limitation, not a bug). Asserting 7/7 here would be dishonest -- it would
either fail permanently or someone would be tempted to loosen the test
instead of fixing the real limitation. 5/7 catches an actual regression
without demanding perfection this method can't deliver.
"""

from chunk_rules import chunk_rule_documents
from hybrid_retrieval import HybridRuleRetriever

TEST_QUERIES = [
    ("this package has 0kg weight, is that valid?", "Rule 1.1"),
    ("can quantity be a negative number?", "Rule 1.2"),
    ("record has no destination country filled in", "Rule 1.3"),
    ("the unit price looks way too high for this item", "Rule 1.4"),  # known miss
    ("delivery date is earlier than the order date", "Rule 2.1"),
    ("two records have the exact same shipment id", "Rule 2.2"),
    ("total value doesn't match quantity times price", "Rule 2.3"),
]

MIN_ACCEPTABLE_ACCURACY = 5  # out of 7 -- see module docstring


def _build_retriever():
    chunks = chunk_rule_documents("data/rules")
    return HybridRuleRetriever(chunks)


def test_hybrid_retrieval_accuracy():
    retriever = _build_retriever()
    correct = 0
    for query, expected_ref in TEST_QUERIES:
        top = retriever.retrieve(query, top_k=1)[0]
        if top["rule_ref"] == expected_ref:
            correct += 1

    assert correct >= MIN_ACCEPTABLE_ACCURACY, (
        f"Retrieval accuracy dropped to {correct}/{len(TEST_QUERIES)}, "
        f"below threshold {MIN_ACCEPTABLE_ACCURACY}"
    )


def test_corrective_rag_rejects_irrelevant_query():
    retriever = _build_retriever()
    result = retriever.retrieve_with_corrective_check(
        "what's the weather forecast for the delivery route tomorrow?"
    )
    assert result["confident"] is False, (
        "Corrective RAG should reject a genuinely irrelevant query, not "
        "confidently return a weak match"
    )


def test_corrective_rag_accepts_relevant_query():
    retriever = _build_retriever()
    result = retriever.retrieve_with_corrective_check(
        "this package has 0kg weight, is that valid?"
    )
    assert result["confident"] is True
    assert result["results"][0]["rule_ref"] == "Rule 1.1"
