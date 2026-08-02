"""
Generates a plain-language explanation for a flagged record.

STAND-IN NOTICE: this sandbox has no internet access to call a real LLM
(no Azure OpenAI, no Anthropic API key available here). generate_explanation()
is a template-based stand-in for what would be an LLM call in production --
isolated behind this one function specifically so swapping in a real LLM
call is a one-function change, not a rewrite. Same principle as the
embedding stand-in in hybrid_retrieval.py and the LLM provider isolation
in Vixiomatic.

When wired to a real LLM, this function would send the flag + retrieved
rule text to the model with a prompt like: "Explain in one plain-language
sentence why this record violates this rule, referencing the specific
field and value." The retrieval + flagging logic upstream does NOT change
either way -- only this function's internals do.
"""


def generate_explanation(flag: dict, retrieved_rule: dict | None, record: dict) -> str:
    """
    flag: {"type", "source", "detail"} from detectors.py
    retrieved_rule: top RAG result dict from hybrid_retrieval.py, or None
                    if Corrective RAG had low confidence
    record: the original shipment record, for referencing actual values
    """
    if retrieved_rule is None:
        return (
            f"Flagged: {flag['detail']}. No matching rule was found in the "
            f"rule corpus with high confidence -- this may be a novel issue "
            f"not yet covered by written data-quality rules."
        )

    rule_ref = retrieved_rule["rule_ref"]
    rule_title = retrieved_rule["title"]

    # Template-based explanation referencing the actual record values --
    # this is the part a real LLM call would generate more naturally/
    # flexibly, but the structure (cite the rule, cite the value, state
    # the likely cause) is the same regardless.
    return (
        f"This record violates {rule_ref} ({rule_title}). "
        f"Specifically: {flag['detail']}. "
        f"Per the rule: this typically indicates a data entry error at "
        f"intake or a mismatch between source systems, and should be "
        f"routed for manual review rather than silently corrected or dropped."
    )
