# Data Quality Copilot

An agentic assistant that flags statistically anomalous shipment/inventory
records using a trained anomaly detection model, and explains *why* a
record was flagged by retrieving and reasoning over written data-quality
rules — combining classical ML (detection) with GenAI/RAG (explanation).

## Status: Day 7 of 7 — complete

## What exists so far
- `src/generate_dataset.py` — generates a synthetic shipment/inventory
  dataset (`data/shipment_records.csv`) with realistic field distributions
  and 7 types of labeled, injected anomalies (used only for evaluation —
  the anomaly detector itself will be trained without seeing these labels).
- `data/rules/` — three data-quality rule documents (field validation,
  date/integrity logic, triage procedure) that the RAG layer will retrieve
  from to explain flagged records.

## Day 2 update — a real finding that reshaped the architecture

Initial plan was: train Isolation Forest on all 5 "numeric" anomaly types.
First evaluation gave 0/7 recall on `negative_quantity` and `zero_weight`,
which looked like a bug. It wasn't a bug in the detector — it was a bug
in the *scope*. Those two, plus `delivery_before_order` and
`total_value_mismatch`, are all bright-line rule violations with a fixed,
known threshold (>0, non-negative, date A before date B, exact tolerance).
Asking an unsupervised model to "discover" a rule I already know how to
check directly was the wrong tool for the job.

**Corrected architecture:**
- `deterministic_checks.py` — exact rule checks (`weight > 0`,
  `quantity >= 0`, `delivery >= order`, duplicate IDs, missing fields,
  total value tolerance). All 6 types: **1.0 precision, 1.0 recall** —
  expected, since these are exact conditions, not statistical estimates.
- `train_anomaly_detector.py` — Isolation Forest, rescoped to ONLY the 2
  anomaly types with no fixed threshold: `extreme_price_outlier` (no
  universal "too expensive" cutoff) and a newly added
  `unusual_price_weight_ratio` (a genuinely multivariate case — neither
  weight nor price alone is extreme, only their combination is
  inconsistent with typical freight density). Result: **0.75 precision,
  0.75 recall** on these two. Also tested whether an engineered
  `price_per_kg` feature improved detection over raw weight+price —
  it didn't (identical F1), an honest negative result worth keeping
  rather than dropping.

This split — deterministic for known rules, ML for genuinely ambiguous
cases — is the real point: it's not about which layer catches more, it's
about using each tool where it's actually justified.

## Day 3 update — RAG layer, plus two real bugs caught before shipping

**Chunking:** rule docs use consistent markdown headers, so chunking is
simply "one rule = one chunk" (11 chunks total) — matching the strategy
to how the source is actually structured, same principle as Day 1.

**Retrieval:** hybrid TF-IDF (semantic stand-in) + BM25, 60/40 weighting
(same convention as SOP Assistant). Embedding calls are isolated in one
function specifically so swapping in a real embedding model (Azure
OpenAI text-embedding-3) later is a one-function change, not a rewrite —
same principle as the LLM provider swap in Vixiomatic. No internet access
in this sandbox to download a pretrained embedding model, so TF-IDF is
the practical stand-in for now.

**Two things caught before trusting the numbers:**
1. Missed 1 of 7 test queries ("unit price too high" -> retrieved Rule
   2.3 instead of 1.4) because Rule 2.3's text happens to repeat the word
   "price" more often, so BM25 (term-frequency-based) mildly over-ranked
   it. This is a genuine limitation of keyword/TF-IDF retrieval, not a
   bug to patch around — exactly the kind of case a real embedding
   model would handle better, since it captures meaning, not just term
   counts.
2. The Corrective RAG confidence check initially passed a genuinely
   irrelevant query ("weather forecast") as "confident". Root cause:
   BM25 scores were normalized by their own per-query maximum, which
   forces the top result to ~1.0 regardless of whether the match is
   actually good — a weak query looks exactly as "confident" as a
   strong one. Fixed by using the semantic (cosine) score for the
   confidence check instead, since it's naturally bounded and
   comparable across different queries. Verified the fix with a
   deliberately irrelevant query, not just re-running the same test set.

Final: 6/7 retrieval accuracy (the 1 miss is an honest, explained
limitation), Corrective RAG confirmed working on both relevant and
irrelevant queries.

## Day 4 update — LangGraph agent, and a real gap it exposed

Built as a genuine LOOP (detect -> process one flag at a time -> loop
until none remain -> finalize), not a straight pipeline -- this is what
actually exercises LangGraph's orchestration (conditional edges + state
carried across iterations), same underlying pattern as the HR assistant's
hand-rolled function-calling loop (capped at 10 iterations there and here,
same safety-bound reasoning).

**No LLM access in this sandbox** (no Azure OpenAI, no API key available)
-- `explain.py`'s `generate_explanation()` is a template-based stand-in,
isolated behind one function so swapping in a real LLM call later doesn't
touch the detection or retrieval logic at all.

**A real gap this caught:** tested the ML-detected `statistical_outlier`
flag (unusual price-to-weight ratio) end-to-end, and it confidently
matched the WRONG rule (Rule 1.1, about zero weight -- this record's
weight wasn't zero). Root cause wasn't a retrieval bug -- I had never
actually written a rule describing the price/weight-ratio anomaly the ML
model detects. Added Rule 1.5 to close that real gap in the corpus, and
re-verified: now matches correctly, and the rest of the retrieval suite
(6/7, corrective check) is unaffected. This is exactly the kind of thing
that's easy to miss when you only test the deterministic-flag paths and
assume the ML path "just works" the same way.

## Day 5 update — MCP server, and a false alarm worth naming

Wrapped the agent's tools (check_shipment_record, retrieve_rule,
list_rules) as an MCP server using the `mcp` SDK's decorator-based server
class. Note: `pip install mcp` currently resolves to 2.0.0, where this
class is named `MCPServer` (in `mcp.server.mcpserver`) rather than the
`FastMCP` name used in earlier 1.x releases -- same decorator pattern
either way, but worth checking the installed version rather than
assuming the API from memory, since this SDK is under active development.

Tested through the actual protocol layer (`mcp.list_tools()` /
`mcp.call_tool()`), not just by calling the underlying Python functions
directly -- the whole point of MCP is the protocol wrapping, so that's
what needed verifying.

**A false alarm worth being honest about:** `list_rules` appeared to only
return 1 of 12 rules at first. Investigated before assuming it was a bug
in the server -- turned out the SDK returns a list-typed result as
multiple separate content items (one per list element), and my test
script only printed the first one. `structured_content` confirmed all 12
were actually present and correct. The bug was in my test script, not the
tool -- worth checking before reporting a false negative just as much as
before trusting a suspiciously good result.

## Day 6 update — REST + GraphQL, and a consistency issue caught first

Built FastAPI (REST) and Strawberry (GraphQL) endpoints, both calling
into `api/core.py` -- which itself calls the ONE canonical LangGraph
agent, not a reimplementation.

**Worth being upfront about:** partway through Day 6, noticed the flag
-> retrieve -> explain loop existed in THREE places by this point (the
LangGraph agent, the MCP server, and a first draft of this REST/GraphQL
core module) -- three copies of the same logic that could silently drift
out of sync. Refactored before shipping: MCP and REST/GraphQL now both
call the same LangGraph agent instance, rather than each maintaining
their own copy. Verified afterward that MCP still works correctly
post-refactor, and that REST and GraphQL return identical results for
the same input record -- confirming they're genuinely two exposures of
one behavior, not two implementations.

Tested via FastAPI's TestClient (REST) and a real GraphQL query/mutation
through the same TestClient (GraphQL) -- not just calling the Python
functions directly, same principle as testing MCP through its actual
protocol layer on Day 5.

## Day 7 update — CI, and one more gap caught before shipping

11 pytest tests across 4 files: deterministic checks (must be perfect),
the ML anomaly detector (real threshold, 0.65 f1 floor against a measured
0.75 baseline -- not asserting perfection a statistical model can't
promise), hybrid retrieval (5/7 floor, honestly accounting for the known
TF-IDF limitation), and full agent integration (including a dedicated
regression test for the exact Day 4 bug: the ML flag must match Rule 1.5,
not an unrelated rule that happens to share a keyword).

**Sanity-checked the test suite itself** before trusting it: deliberately
broke the zero_weight check, confirmed the test suite actually caught it
(not a vacuous pass), then restored it. A test suite that always passes
regardless of whether the code is broken is worse than no test suite.

**One more gap caught here:** the CI workflow initially assumed
`anomaly_model.joblib` would just exist. It doesn't -- this repo has no
committed binary artifacts, and a fresh checkout wouldn't have one either.
`detectors.py` silently skips the ML layer if the file is missing (a
deliberate design choice so a missing model doesn't hard-crash the
system), which would have made the ML integration test fail on a totally
clean CI run for a reason that had nothing to do with the actual logic.
Fixed by having CI generate the dataset and train the model as explicit
steps before running tests, then verified this exact sequence locally
end-to-end (deleted both generated files, reran generate -> train -> test
in order) rather than trusting the YAML would work.

## Project complete — final honest summary

**What's genuinely solid:** deterministic rule checks (perfect by
construction), hybrid RAG with a real Corrective RAG safety net, a
properly-scoped ML anomaly detector (measured 0.75 f1, not assumed), one
canonical LangGraph agent (not three drifting copies), MCP/REST/GraphQL
all verified through their actual protocols, and a CI pipeline that
builds its own fixtures rather than trusting committed artifacts.

**What's an honest stand-in, not production-ready:** the "LLM" embedding
step is TF-IDF (no internet access to a real embedding model in this
sandbox) and the "LLM" explanation step is a template (no LLM API key
available here) -- both isolated behind one function each, specifically
so swapping in Azure OpenAI later doesn't touch retrieval or agent logic.

**What was deliberately NOT attempted:** Java/Spring Boot, SOAP, GCP,
Snowflake, Splunk, SFTP, real MQ -- a week isn't enough to fake genuine
depth in these, and claiming familiarity would be the overclaiming risk
this whole build was meant to avoid.
- Day 2: Train and evaluate an Isolation Forest anomaly detector against
  the labeled dataset (precision/recall, not just "it looks right").
- Day 3: Hybrid RAG (FAISS + BM25) with a Corrective RAG relevance check
  over the rule documents.
- Day 4: LangGraph agent combining the anomaly detector's output with
  RAG-retrieved rules to generate plain-language explanations.
- Day 5: MCP server wrapping the agent's tools.
- Day 6: FastAPI (REST) + GraphQL endpoints.
- Day 7: GitHub Actions regression tests (retrieval accuracy + detector
  precision/recall), final polish.

## Design decisions worth remembering
- **Isolation Forest, not a neural net** — tabular data with a handful of
  features doesn't need deep learning; Isolation Forest is the standard,
  fast, unsupervised choice for this kind of anomaly detection.
- **Ground truth labels are eval-only** — `is_anomaly` / `anomaly_type` in
  the dataset exist purely so precision/recall can be measured. They must
  never be fed to the (unsupervised) detector itself.
- **Classical ML flags, GenAI explains** — the detector produces a score,
  not an explanation; RAG + the LLM turn that score into a reason a human
  can actually act on.
