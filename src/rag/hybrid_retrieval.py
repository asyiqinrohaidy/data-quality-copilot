"""
Hybrid retrieval over the rule chunks: TF-IDF (semantic stand-in) + BM25
(keyword), combined 60/40 -- same weighting convention as the SOP
Assistant project, kept consistent rather than re-tuned arbitrarily.

Why TF-IDF instead of a real embedding model right now: this sandbox has
no internet access to download pretrained embedding weights or call a
cloud embedding API (Azure OpenAI, etc). TF-IDF is a legitimate, fully
offline dense-ish representation that captures term overlap and weighting
-- it won't catch true synonyms the way a transformer embedding would, but
it's a fair stand-in for testing the retrieval PIPELINE and scoring logic
now. The embedding call is isolated in `embed_corpus()` / `embed_query()`
specifically so swapping in Azure OpenAI's text-embedding-3 later is a
one-function change, not a rewrite -- same design principle as the LLM
provider swap in Vixiomatic.

Corrective RAG: after retrieval, check whether the top combined score
clears a minimum relevance threshold. Below threshold means "no rule in
the corpus actually explains this query" -- the system should say so
rather than force-feed a weak, likely-irrelevant chunk to the LLM. This
threshold check is a lightweight stand-in for Day 4, where the LLM itself
will judge relevance directly once real LLM access is wired in.
"""

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SEMANTIC_WEIGHT = 0.6
BM25_WEIGHT = 0.4
CORRECTIVE_THRESHOLD = 0.15  # on semantic (cosine) score specifically -- see note below


class HybridRuleRetriever:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.texts = [c["text"] for c in chunks]

        # Semantic stand-in: TF-IDF vectors (see module docstring)
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = self.vectorizer.fit_transform(self.texts)

        # Keyword layer: BM25 over simple whitespace tokenization
        tokenized = [t.lower().split() for t in self.texts]
        self.bm25 = BM25Okapi(tokenized)

    def _semantic_scores(self, query: str) -> np.ndarray:
        query_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(query_vec, self.tfidf_matrix)[0]
        return sims

    def _bm25_scores(self, query: str) -> np.ndarray:
        tokenized_query = query.lower().split()
        scores = np.array(self.bm25.get_scores(tokenized_query))
        # Normalize to 0-1 so it's comparable to cosine similarity scale
        max_score = scores.max() if scores.max() > 0 else 1.0
        return scores / max_score

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        semantic = self._semantic_scores(query)
        bm25 = self._bm25_scores(query)
        combined = SEMANTIC_WEIGHT * semantic + BM25_WEIGHT * bm25

        ranked_idx = np.argsort(combined)[::-1][:top_k]

        results = []
        for idx in ranked_idx:
            results.append({
                **self.chunks[idx],
                "score": float(combined[idx]),
                "semantic_score": float(semantic[idx]),
                "bm25_score": float(bm25[idx]),
            })
        return results

    def retrieve_with_corrective_check(self, query: str, top_k: int = 3) -> dict:
        """
        Corrective RAG layer: retrieve, then check the top result actually
        clears a minimum relevance bar before trusting it.

        Uses the SEMANTIC score specifically, not the combined score. BM25
        is normalized by its own per-query maximum for the combination
        step (so it's comparable to cosine similarity within one query's
        ranking) -- but that same normalization means a weak query still
        gets a top BM25 score of ~1.0, since it's relative to that query's
        own best match, not an absolute strength measure. Cosine
        similarity doesn't have that problem: it's naturally bounded and
        means the same thing across different queries, which is exactly
        what a cross-query confidence threshold needs.
        """
        results = self.retrieve(query, top_k=top_k)
        top_semantic_score = results[0]["semantic_score"] if results else 0.0

        if top_semantic_score < CORRECTIVE_THRESHOLD:
            return {
                "confident": False,
                "results": results,
                "message": "No rule in the corpus scored high enough to confidently answer this query.",
            }

        return {
            "confident": True,
            "results": results,
            "message": None,
        }


if __name__ == "__main__":
    from chunk_rules import chunk_rule_documents

    chunks = chunk_rule_documents("data/rules")
    retriever = HybridRuleRetriever(chunks)

    test_query = "shipment has a weight of 0kg, is that allowed?"
    result = retriever.retrieve_with_corrective_check(test_query)

    print(f"Query: {test_query}")
    print(f"Confident: {result['confident']}")
    for r in result["results"]:
        print(f"  [{r['score']:.3f}] {r['rule_ref']} — {r['title']}")
