# NLQ-Engine


Ask your database questions in plain English. Get SQL back. Get answers.


```
"How many inbound orders were confirmed last week?"
→ SELECT COUNT(*) FROM tblinboundheader WHERE status_id = 24 AND ...
→ "142 inbound orders were confirmed between June 16–22."
```


No cloud. No API keys. Runs entirely on your machine via Ollama.
Privacy First

---

## What it is

A local-first NLQ-to-SQL engine that learns your database schema and lets anyone query it in plain English. You point it at your database, it reads and understands your schema, and from that point on your data is one question away.

Built originally for a warehouse management system, but the architecture is domain-agnostic. The "WMS knowledge" lives entirely in two config files — swap those out and the engine works for any business database.

**Want this for your company?** The model stack is fully configurable. Running a larger deployment with budget for GPT-4o or Claude? Swap the Ollama calls in `ollama_client.py` for any OpenAI-compatible API. Running on-prem with a beefy GPU cluster? Point it at a self-hosted 70B. The pipeline doesn't care — it's just REST calls.

> Built by [Akhil S] https://akhil-s-cv.netlify.app/ — reach out if you want this adapted for your stack.

---

## How it works

A question passes through five stages:

**1. Intent Guard** — a small, fast model reads the question and decides if it's a legitimate business query or an injection/exfiltration attempt. Fails open if unavailable (SQL guard still runs downstream).

**2. Disambiguation** — three layers, cheapest first. Meta-questions ("list tables", "what columns does X have") get answered directly from schema with zero LLM cost. Ambiguous questions get flagged before wasting a generation call.

**3. SQL Generation** — the main model builds the query. It gets a GraphRAG-enriched schema (FK/BFS traversal, not flat table dumps), dialect-specific syntax rules, few-shot examples from your training pairs, and any domain-specific anchor constraints from config. A paren-balance fixer runs post-generation.

**4. SQL Guard** — pure regex, no LLM, deterministic. Blocks anything that isn't a SELECT. Blocks dangerous keywords, injection patterns, and system tables. Read-only DB credentials are the final backstop.

**5. Response Polish** — a language model turns the raw result set into a natural language answer. Skipped on failure.

Results export to CSV, Excel, or DOCX. The DOCX includes the original question and generated SQL as an audit trail, and optionally LLM-narrated statistical analysis.

---

## Model stack

These are the defaults. Every model is a one-line config change.

| Role | Default | Swap with |
|---|---|---|
| SQL generation + retry | `mistral-nemo:12b` | any instruction-tuned model with strong SQL |
| Critic + error diagnosis | `qwen2.5-coder:7b` | any code model |
| Intent guard + disambiguation | `llama3.2:3b` | any small, fast model |
| Response polish | `llama3.1:8b` | any general instruction model |
| Embeddings | `nomic-embed-text` | any embedding model Ollama supports |

For enterprise deployments: swap the Ollama client for GPT-4o, Claude, or any self-hosted model behind an OpenAI-compatible endpoint. The pipeline is model-agnostic — better models produce better SQL.

---

## Supported databases

MSSQL, PostgreSQL, MySQL, SQLite — via SQLAlchemy. Dialect-specific SQL rules (TOP N vs LIMIT, GETDATE vs NOW, bracket quoting vs double quotes, etc.) are injected into the generation prompt automatically.

---

## Setup

**Prerequisites:** Python 3.11+, [Ollama](https://ollama.ai) installed and running.

```bash
pip install -r requirements.txt
```

Pull the default models:
```bash
ollama pull mistral-nemo:12b
ollama pull qwen2.5-coder:7b
ollama pull llama3.2:3b
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

**Connect to your database:**

```bash
POST /connect
{
  "db_url": "mssql+pyodbc://user:pass@server/db?driver=ODBC+Driver+17+for+SQL+Server",
  "tables": ["orders", "inventory", "customers", ...]
}
```

This crawls your schema, generates human-readable descriptions for every table and column, and indexes everything into Qdrant. Poll `/status` to track progress. If it gets interrupted, `/connect` again — it resumes table by table.

**Schema changed?** Run `/learn` to re-index without reconnecting.

**Index your training pairs:**

```bash
python training_runner.py                   # validate + index
python training_runner.py --validate-only   # just check, don't index
python training_runner.py --force           # re-validate everything
python training_runner.py --trust           # skip DB execution, trust the SQL
```

---

## Teaching it your domain

Three config files are all you need to adapt this to any business domain:

**`glossary.json`** — maps business terminology to SQL logic. What does "confirmed order" mean in your schema? What status code is "failed"? What's the formula for "current stock"? This is where you write that down once, and the engine knows it forever.

**`anchor_rules.json`** — enforces specific tables for specific question patterns. Use sparingly — only for genuinely unambiguous cases. Over-anchoring breaks legitimate queries.

**`training_pairs.json`** — curated question→SQL examples. The better this file, the better the engine. Generate a bootstrap set automatically, then curate manually.

---

## Generating training pairs

`training_generator.py` bootstraps `training_pairs.json` from four sources:

```bash
python training_generator.py --db-url "..." --all           # all sources
python training_generator.py --db-url "..." --source schema # just schema-derived pairs
python training_generator.py --db-url "..." --all --dry-run # generate but don't write
```

Sources: schema descriptions, glossary terms, FK graph multi-join patterns, and web-sourced domain terminology mapped to your schema. Pairs are deduplicated by embedding similarity before saving.

---

## API reference

| Endpoint | Method | Description |
|---|---|---|
| `/connect` | POST | Connect DB, crawl schema, enrich, index |
| `/learn` | POST | Re-run setup on already-connected DB |
| `/ask` | POST | Ask a natural language question |
| `/status` | GET | Health + system state |
| `/reset` | POST | Clear conversation history |
| `/history` | GET | View conversation history |
| `/export/csv` | GET | CSV of last result (`?raw=true` for original column names) |
| `/export/excel` | GET | Excel of last result |
| `/export/docx` | GET | DOCX with audit trail (`?analysis=true` for LLM narration) |

---

## Project structure

```
nlq-engine/
├── api/
│   ├── routes.py              # FastAPI endpoints
│   └── export_utils.py        # CSV + DOCX export logic
├── backend/
│   ├── core/
│   │   ├── db_connector.py    # SQLAlchemy connection management
│   │   ├── schema_crawler.py  # Schema introspection
│   │   ├── schema_enricher.py # LLM-generated table/column descriptions
│   │   ├── relation_builder.py # FK graph construction
│   │   └── usage_tracker.py   # Query analytics
│   ├── llm/
│   │   ├── prompt_builder.py  # All LLM prompt templates
│   │   ├── ollama_client.py   # Model API wrapper (swap this for cloud models)
│   │   └── query_head.py      # SQL generation pipeline
│   └── security/
│       ├── intent_guard.py    # LLM-based question filter
│       └── sql_guard.py       # Regex-based SQL safety check
├── store.py                   # Qdrant vector store (3 collections)
├── disambiguator.py           # Pre-pipeline question classifier
├── training_generator.py      # Bootstrap training pairs
├── training_runner.py         # Validate + index training pairs
├── glossary.json              # Domain term → SQL mappings
├── anchor_rules.json          # Table enforcement rules
└── training_pairs.json        # Curated question→SQL examples
```

---

## Known quirks

**Mistral adds extra parens.** `mistral-nemo:12b` frequently generates an unbalanced closing paren on complex queries. `clean_sql()` fixes this automatically. If you swap to a different model and stop seeing this, you can remove that step.

**RAG `top_k` is 15, not 5.** On a typical table whitelist, 5 was 2.5% coverage — not enough for multi-table queries. If your schema is much larger, tune this in `query_head.py`.

**Intent guard fails open.** If the guard model is unavailable, questions pass through to the SQL guard. Intentional — availability matters more than a redundant safety layer already covered by regex.

---

## Fresh start checklist

Switching databases, or something went wrong:

1. Delete `schema_enrichment.json`
2. Delete `qdrant_data/`
3. `POST /connect` with the new connection string
4. Let enrichment finish (interrupt and reconnect anytime — it resumes)
5. `python training_runner.py` to index your pairs

---

> Built by [Akhil S] https://akhil-s-cv.netlify.app/
