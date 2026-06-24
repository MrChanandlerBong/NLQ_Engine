# Column-Level RAG — Wiring Guide

## What you got: `store.py` (updated, drop-in replacement)

## What you need to patch: 2 files, ~10 lines each


---

## PATCH 1: query_head.py

### Find this block (around step 2, after RAG table retrieval):

```python
    # 2. RAG — relevant tables
    full_schema = crawl_schema()
    relevant_tables = retrieve_relevant_tables(question, top_k=5)
    filtered_schema = {
        "tables": {
            t: full_schema["tables"][t]
            for t in relevant_tables if t in full_schema["tables"]
        }
    }
    if not filtered_schema["tables"]:
        filtered_schema = full_schema
```

### Add this right after it (before step 3):

```python
    # 2b. Column-level RAG — relevant columns
    from backend.knowledge.store import retrieve_relevant_columns, format_columns_for_prompt
    relevant_cols = retrieve_relevant_columns(question, top_k=10)
    column_context = format_columns_for_prompt(relevant_cols)
```

### Then find the prompt building call (step 6):

```python
    prompt = build_sql_generation_prompt(
        question, filtered_schema,
        examples=examples,
        join_paths=join_paths,
        glossary_context=glossary_context,
    )
```

### Add the new param:

```python
    prompt = build_sql_generation_prompt(
        question, filtered_schema,
        examples=examples,
        join_paths=join_paths,
        glossary_context=glossary_context,
        column_context=column_context,       # <-- NEW
    )
```

### Same change for the retry prompt (in the self-correction block):

```python
    retry_prompt = build_sql_retry_prompt(
        question, filtered_schema, sql, error_msg,
        join_paths=join_paths,
        glossary_context=glossary_context,
        column_context=column_context,       # <-- NEW
    )
```


---

## PATCH 2: prompt_builder.py

### Find the function signature:

```python
def build_sql_generation_prompt(
    question: str,
    schema: dict,
    examples: list = None,
    join_paths: str = "",
    glossary_context: str = "",
) -> str:
```

### Add the new param:

```python
def build_sql_generation_prompt(
    question: str,
    schema: dict,
    examples: list = None,
    join_paths: str = "",
    glossary_context: str = "",
    column_context: str = "",              # <-- NEW
) -> str:
```

### Find where joins_text and glossary_text are built, add after glossary_text:

```python
    columns_text = ""
    if column_context:
        columns_text = f"\n{column_context}\n"
```

### Find the prompt template string and inject columns_text after glossary_text:

```python
    prompt = f"""You are a SQL expert. Generate a SQLite SQL query to answer the user's question.

DATABASE SCHEMA:
{schema_text}
{joins_text}
{glossary_text}
{columns_text}
{examples_text}
RULES:
...
```

### Do the same for build_sql_retry_prompt — add column_context param and inject it.


---

## PATCH 3: routes.py (/connect and /learn)

### In the setup background task (the function that runs crawl → enrich → embed):

Find where `index_descriptions(enrichment)` is called. Add right after it:

```python
from backend.knowledge.store import index_columns
index_columns(schema, enrichment)
```

You already have `schema` (from crawl_schema) and `enrichment` (from enrich_schema)
in scope at that point — no new variables needed.


---

## That's it. Three patches, ~20 lines total.
