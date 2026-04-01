# Cashflo NLP-to-SQL Engine

> Natural language interface for querying Accounts Payable data.
> Ask questions in plain English — get accurate SQL and results.

---

## Problem Chosen

**Problem B: Semantic Layer on a Database for NLP-to-Query Conversion**

Build a system that lets non-technical AP teams query invoice, vendor, payment, and PO data in plain English, without writing SQL.

---

## Architecture

```
User Question
     |
     v
+-------------+     +---------------------------+
| Query Cache  |---->| Return cached SQL + result |
+------+------+     +---------------------------+
       | miss
       v
+------------------+
| Synonym / Metric |
| Temporal Resolver|
+--------+---------+
         |
         v
+------------------+
| Ambiguity Check  |----> State assumption or ask user
+--------+---------+
         |
         v
+------------------+
| Multi-Turn Check |----> Inject prior SQL context if follow-up
+--------+---------+
         |
         v
+------------------+     +---------------------+
| LLM Prompt       |---->| Groq (Llama 3)      |
| Builder          |     | Gemini fallback      |
+------------------+     +----------+----------+
                                    |
                                    v
                       +------------------+
                       | SQL Validator    |----> Retry up to 3x on failure
                       +--------+---------+
                                |
                                v
                       +------------------+
                       | SQLite Executor  |
                       +--------+---------+
                                |
                  +-------------+-------------+
                  v                           v
       +------------------+       +---------------------+
       | Plain-English    |       | Visualization       |
       | Explainer        |       | Suggester           |
       +------------------+       +---------------------+
                  |                           |
             +----+---------------------------+----+
             |         Final Response              |
             |  sql / rows / explanation / chart  |
             +-------------------------------------+
```

---

## Features

| Feature | Detail |
|---------|--------|
| **Semantic Layer** | YAML-driven config: 12 tables, 13 business metrics, 427 synonym mappings, 21 temporal expressions |
| **NLP-to-SQL** | Groq (Llama 3) with schema-aware, few-shot prompts; Google Gemini as fallback |
| **SQL Validation** | Schema + `EXPLAIN`-based validation, up to 3 auto-retries |
| **Multi-Turn Conversations** | Follow-up detection (pronouns, modifiers, pivot keywords) with context-aware SQL modification |
| **Query Cache** | Jaccard similarity (default threshold 80%) — same question, different phrasing returns instant result |
| **Visualization Suggestions** | Auto-picks KPI / bar / horizontal bar / grouped bar / line / pie / table from result shape |
| **Ambiguity Handling** | Detects vague queries ("top vendors", "revenue"), states default assumption or prompts user |
| **Schema Auto-Discovery** | `python -m src.semantic_layer.schema_discovery` introspects any SQLite DB and generates a draft YAML |
| **Plain-English Explanations** | Every query comes with a step-by-step explanation of the SQL logic |
| **Three Interfaces** | Interactive CLI (Rich), REST API (FastAPI), Demo UI (Streamlit + Plotly) |

---

## Project Structure

```
cashflo-nlp-sql/
├── config/
│   └── semantic_layer.yaml        # Business semantic definitions
├── db/
│   ├── seed.py                    # Seeds the SQLite database
│   └── cashflo_sample.db          # SQLite database (created by seed.py)
├── src/
│   ├── app.py                     # FastAPI REST API
│   ├── cli.py                     # Rich interactive REPL
│   ├── query_engine/
│   │   ├── __init__.py            # QueryPipeline (main orchestrator)
│   │   ├── sql_generator.py       # LLM prompt + call (Groq / Gemini)
│   │   ├── sql_validator.py       # SQL validation + retry
│   │   ├── executor.py            # SQLite execution
│   │   └── explainer.py          # Plain-English explanation
│   ├── semantic_layer/
│   │   ├── loader.py              # SemanticLayer YAML loader
│   │   ├── resolver.py            # Synonym / metric / temporal / ambiguity resolver
│   │   └── schema_discovery.py    # Auto-discovery from live DB schema
│   ├── conversation/
│   │   ├── manager.py             # ConversationManager (follow-up detection)
│   │   └── cache.py               # QueryCache (Jaccard similarity LRU)
│   └── visualization/
│       └── suggester.py           # VisualizationSuggester (chart type picker)
├── tests/
│   ├── conftest.py                # Shared pytest setup
│   ├── test_conversation.py       # Multi-turn + cache unit tests (mocked LLM)
│   ├── test_visualization.py      # Visualization + ambiguity unit tests
│   ├── test_semantic_layer.py     # Semantic layer unit tests
│   ├── test_cache.py              # QueryCache unit tests
│   └── test_queries.py            # Full integration tests (requires API key)
├── ui/
│   └── streamlit_app.py           # Streamlit demo UI
├── .env.example                   # Environment variable template
├── requirements.txt
└── README.md
```

---

## Setup

### Prerequisites

- Python 3.11+
- Groq API key (free) — get one at <https://console.groq.com> — **or** Google Gemini API key at <https://aistudio.google.com/apikey>

### Installation

```
git clone <repo-url>
cd cashflo-nlp-sql

pip install -r requirements.txt

copy .env.example .env
# Open .env and set GROQ_API_KEY=your_key_here

python db/seed.py          # Creates db/cashflo_sample.db with 101 invoices
```

### Run

```
# Interactive CLI
python -m src.cli

# REST API  (http://localhost:8000/docs for Swagger UI)
python -m uvicorn src.app:app --reload --port 8000

# Streamlit demo UI
python -m streamlit run ui/streamlit_app.py
```

---

## Sample Queries

Below are representative queries and the SQL the system generates.

### Simple count

```
> How many invoices were raised?

SELECT COUNT(*) AS invoice_count FROM invoices;
-- Result: 101
```

### Synonym resolution — "bills" → invoices

```
> Show me all unpaid bills.

SELECT i.invoice_number, i.grand_total, i.status, v.name AS vendor_name
FROM invoices i
JOIN vendors v ON i.vendor_id = v.id
WHERE i.status NOT IN ('paid', 'rejected')
ORDER BY i.invoice_date DESC;
-- 68 rows returned
```

### Aggregation with metric

```
> What is the total outstanding amount?

SELECT ROUND(SUM(i.grand_total), 2) AS outstanding_amount
FROM invoices i
WHERE i.status IN ('approved', 'validated', 'on_hold', 'received', 'partially_paid');
-- Result: ₹2.15 Cr
```

### Window function — ranking

```
> Rank vendors by total invoice value.

SELECT v.name AS vendor_name,
       ROUND(SUM(i.grand_total), 2) AS total_invoice_value,
       RANK() OVER (ORDER BY SUM(i.grand_total) DESC) AS rank
FROM invoices i
JOIN vendors v ON i.vendor_id = v.id
GROUP BY v.id, v.name
ORDER BY rank;
-- 15 rows, horizontal bar chart suggested
```

### Multi-turn — follow-up question

```
> Show outstanding invoices by vendor.
-- [returns 15 rows]

> Now show only the top 3.

-- Follow-up detected (modification_type: limit)
-- Previous SQL modified with LIMIT 3
-- 3 rows returned
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Liveness probe |
| `POST` | `/ask` | Generate SQL + execute from natural language |
| `POST` | `/ask/clarify` | Re-run after user picks a clarification option |
| `GET` | `/schema` | Semantic layer: tables, metrics, synonym count |
| `GET` | `/cache/stats` | Cache hit/miss stats for a session |
| `POST` | `/session/reset` | Clear conversation history for a session |
| `GET` | `/sessions` | List active sessions |

### Example — POST /ask

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "List all vendors on the watchlist", "session_id": "demo"}'
```

```json
{
  "question": "List all vendors on the watchlist",
  "sql": "SELECT v.id, v.name, v.rating ... FROM vendors v WHERE v.is_watchlist = 1",
  "assumption": "Watchlist flag = is_watchlist = 1",
  "explanation": "Filters the vendors table for those flagged as watchlist vendors.",
  "result": {"rows": [...], "columns": [...], "row_count": 2},
  "visualization": {"chart_type": "table", ...},
  "from_cache": false,
  "validation_passed": true,
  "retry_count": 0,
  "processing_time_ms": 1240
}
```

---

## Design Decisions

1. **YAML for the semantic layer** — Human-readable, easy to version-control and extend. A YAML diff is far more reviewable than a database schema migration.

2. **Groq (Llama 3) as primary LLM** — Free tier (100k tokens/day on 70B, 500k/day on 8B), low latency, and works without regional restrictions. Google Gemini is supported as a fallback via the same interface.

3. **Few-shot prompting over fine-tuning** — Six hand-crafted SQL examples in the prompt cover simple, join, aggregation, window, and multi-turn patterns. Fine-tuning would require labelled data and a longer iteration cycle.

4. **SQLite `EXPLAIN` for validation** — `EXPLAIN query plan` catches syntax errors and unknown table/column references without executing the query. This avoids side effects and is fast enough to run on every generated SQL before execution.

5. **Jaccard similarity for cache** — Works on token overlap with no embedding dependency. Simple to audit: `|A ∩ B| / |A ∪ B|`. Performs well for paraphrased AP questions where the domain vocabulary is limited.

6. **Per-session pipeline instances in the API** — Each `session_id` gets its own `QueryPipeline` with independent `ConversationManager` and `QueryCache`. Conversations don't bleed between users. LRU eviction (100 sessions max, 4 h TTL) keeps memory bounded.

7. **Whole-token column-name matching in the viz suggester** — Splitting column names on `_` and matching against token sets prevents false positives like `payment_terms_days` being classified as a date column because `day` appears as a substring.

---

## AI Tools Used

- **Claude Code (Sonnet 4.6)** — Used throughout all 6 development phases as a coding assistant and pair programmer:
  - Phases 1–2: Designed the SemanticLayer YAML schema, wrote the loader, resolver, SQL generator, validator, executor, and explainer with test-driven iteration.
  - Phase 3: Designed and implemented `ConversationManager` (follow-up detection, modification-type classification) and `QueryCache` (Jaccard similarity, LRU eviction).
  - Phase 4: Built `VisualizationSuggester` (column-type heuristics, chart-type decision tree) and enhanced `Resolver.detect_ambiguity()` with entity/metric/scope/timeframe patterns.
  - Phase 5: Wrote the FastAPI app (session management, 7 endpoints), Streamlit UI (Plotly chart rendering, clarification flow), and Rich CLI (REPL with metadata display).
  - Phase 6: Wrote the test suites (`test_semantic_layer.py`, `test_cache.py`, `test_queries.py`) and this README.
  - All generated code was reviewed and refined iteratively, with failing tests driving fixes.

- **Groq (Llama 3.3 70B / Llama 3.1 8B)** — Used as the LLM inside the pipeline itself for SQL generation and plain-English explanation. Not used for development.

---

## Running Tests

```
# Offline tests only (no API key required)
python -m pytest tests/ -v --ignore=tests/test_queries.py

# Full suite including integration tests (requires GROQ_API_KEY or GEMINI_API_KEY)
python -m pytest tests/ -v

# Specific test file
python -m pytest tests/test_cache.py -v
python -m pytest tests/test_semantic_layer.py -v
```

Expected results with no API key:

```
tests/test_conversation.py       3 passed
tests/test_visualization.py      4 passed
tests/test_semantic_layer.py    25 passed
tests/test_cache.py             19 passed
tests/test_queries.py           30 skipped  (no API key set)
```

---

## Known Limitations

1. **Temporal edge cases** — Fiscal-year vs calendar-year quarter boundaries are not handled. "This quarter" always means calendar quarter.

2. **Complex follow-up pivots** — Multi-turn works well for modifications (filter, sort, limit, group by) but may hallucinate when a follow-up completely changes the topic while using pronouns like "those."

3. **No streaming** — LLM responses are waited on fully before display. For the CLI and API this means a 1–3 s pause per query.

4. **Single-database, SQLite only** — The executor is hardcoded to SQLite. Adapting to PostgreSQL or BigQuery would require a database abstraction layer.

5. **Jaccard cache sensitivity** — Two questions with overlapping stop-words but different intent can produce false cache hits. Semantic embeddings would improve precision.

---

## What I Would Do With More Time

1. **Semantic embeddings for cache** — Replace Jaccard with sentence-transformers for intent-level similarity rather than token-overlap.

2. **SQL AST manipulation** — Use `sqlglot` to parse and modify SQL programmatically in multi-turn follow-ups, instead of injecting hints into the prompt.

3. **Result caching** — Cache query results (not just SQL) with a short TTL so repeated identical queries don't hit the database.

4. **User feedback loop** — Thumbs-up/down on generated SQL; log corrections to build a fine-tuning dataset over time.

5. **Federated query support** — Adapter pattern to support PostgreSQL, BigQuery, and Snowflake without changing the pipeline.

6. **Async FastAPI** — Convert pipeline execution to async with `asyncio` so the API can handle concurrent requests without blocking.
