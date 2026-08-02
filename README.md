# Data Quality Copilot

An agentic assistant that flags statistically anomalous shipment/inventory
records using a trained anomaly detection model, and explains *why* a
record was flagged by retrieving and reasoning over written data-quality
rules, combining classical ML (detection) with GenAI/RAG (explanation).

Reachable via a web UI, an MCP server, a REST API, and a GraphQL API so
all backed by the same LangGraph agent.

## How it works

1. A shipment/inventory record comes in (weight, quantity, price, dates,
   destination, etc.), via the web UI, a CSV upload, or an API call.
2. **Deterministic rule checks** run first: exact conditions like
   `weight > 0`, `quantity >= 0`, `delivery_date >= order_date`, duplicate
   shipment IDs, and total-value consistency. These catch bright-line
   violations with certainty.
3. **A trained Isolation Forest model** checks for statistically unusual
   records that don't violate any fixed rule. For example, a price and
   weight combination that's individually plausible but jointly
   inconsistent with typical freight density.
4. For every flagged issue, a **hybrid retrieval layer** (semantic +
   keyword search) finds the relevant written data-quality rule, guarded
   by a **Corrective RAG** confidence check so if nothing retrieved is
   actually relevant, the system says so instead of citing a weak match.
5. A plain-language explanation is generated for each issue, orchestrated
   through a **LangGraph** agent that processes flags one at a time.
6. The same agent is exposed three ways: **MCP**, **REST**, and
   **GraphQL** so there's one canonical implementation, not three
   drifting copies.

## Project structure

```
src/
  generate_dataset.py     synthetic shipment/inventory dataset generator
  deterministic_checks.py exact rule-based validation
  train_anomaly_detector.py  Isolation Forest training + evaluation
  agent/                  detection + explanation + LangGraph orchestration
  rag/                    chunking, hybrid retrieval, Corrective RAG
  mcp_server/             MCP tool server
  api/                    REST + GraphQL + the web frontend
data/
  shipment_records.csv    generated dataset (regenerate via the script above)
  rules/                  data-quality rule documents the RAG layer retrieves from
tests/                    11 pytest regression tests
.github/workflows/ci.yml  CI: builds fixtures fresh, then runs the test suite
```

## Design decisions

**Isolation Forest, not a neural net.** Tabular data with a handful of
features doesn't need deep learning so Isolation Forest is the standard,
fast, unsupervised choice for this kind of anomaly detection.

**The anomaly detector is scoped to only genuinely ambiguous cases.**
Early on, the model was set up to catch every "numeric" anomaly type,
including things like negative quantities and zero weights. Those are
actually bright-line rule violations with a fixed, known threshold and
asking an unsupervised model to rediscover a rule that's already known is
the wrong tool for the job. The detector is scoped to only the two
anomaly types with no fixed threshold (`extreme_price_outlier` and a
genuinely multivariate `unusual_price_weight_ratio`), while everything
else is handled deterministically. Measured result on the held-out
evaluation set: **1.0 precision/recall** on all 6 deterministic checks
(expected, since these are exact conditions), and **0.75 precision/recall**
on the two ML-scoped anomaly types.

**Ground truth labels are eval-only.** `is_anomaly` / `anomaly_type` in
the generated dataset exist purely so precision/recall can be measured and
they are never fed to the (unsupervised) detector itself.

**Classical ML flags, GenAI explains.** The detector produces a score,
not an explanation; retrieval + a language model turn that score into a
reason a person can actually act on.

**One canonical agent, not duplicated logic.** The MCP server, REST API,
and GraphQL API all call the same LangGraph agent rather than each
maintaining their own copy of the detect → retrieve → explain flow.

**Hybrid retrieval with a safety net.** Rule retrieval combines semantic
and keyword search (60/40 weighting), backed by a Corrective RAG
confidence check... verified to correctly reject genuinely irrelevant
queries rather than confidently returning the closest (but wrong) match.
On a 7-query evaluation set, retrieval scores 6/7... the one miss is a
known, explained limitation of keyword/TF-IDF matching, not a bug.

**Column-safe CSV batch checking.** Uploading a CSV with mismatched
column names never guesses silently so it suggests likely matches based
on name similarity and only proceeds once the mapping is explicitly
confirmed.

## Honest limitations

- **The embedding step is TF-IDF, not a hosted embedding model**, and the
  explanation step is template-based rather than a live LLM call... both
  were built without internet access to a real embedding/LLM API. Both
  are isolated behind a single function each, specifically so swapping
  in a real model (e.g. Azure OpenAI) is a small, contained change.
- **Not attempted:** Java/Spring Boot, SOAP, GCP, Snowflake, Splunk,
  SFTP, real MQ, or genuinely large-scale data pipelines so this project's
  dataset and infrastructure are demo-scale and not production-volume.

## Running it

```bash
python -m venv venv
venv\Scripts\activate        # or: source venv/bin/activate
pip install -r requirements.txt

python src/generate_dataset.py
python src/train_anomaly_detector.py

python -m pytest tests/ -v   # 11 tests

cd src/api
uvicorn main:app --reload    # web UI + REST at /  ·  GraphQL playground at /graphql
```

## Testing & CI

11 pytest tests cover deterministic rule checks (must be perfect),
anomaly detector precision/recall (a real threshold, not perfection),
retrieval accuracy and the Corrective RAG confidence check, and full
agent integration, including a dedicated regression test ensuring the
ML-detected anomaly type matches its correct rule, not merely the
nearest lexical match. GitHub Actions builds the dataset and trains the
model fresh on every run, rather than relying on a committed model
artifact.
