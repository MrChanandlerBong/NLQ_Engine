"""
prompt_builder.py — every LLM prompt template lives here.
"""

import json
import re
from datetime import date


def _dialect_label(dialect: str) -> str:
    """Return a human-readable dialect name for the prompt."""
    labels = {
        "mssql": "Microsoft SQL Server (T-SQL)",
        "postgresql": "PostgreSQL",
        "mysql": "MySQL",
        "sqlite": "SQLite",
    }
    return labels.get(dialect, dialect)


def _dialect_rules(dialect: str) -> str:
    """Return dialect-specific SQL rules for the prompt."""
    if dialect == "mssql":
        return """- Use TOP N instead of LIMIT N (e.g. SELECT TOP 10 * FROM table)
- Use GETDATE() instead of NOW() or CURRENT_TIMESTAMP for current date/time
- Use DATEADD / DATEDIFF for date arithmetic (not INTERVAL or DATE_SUB)
- Use + for string concatenation (not || or CONCAT)
- Use CAST(x AS NVARCHAR) for string conversion
- Use square brackets [column] for reserved words, not double quotes"""
    elif dialect == "postgresql":
        return """- Use LIMIT N for row limits
- Use NOW() or CURRENT_TIMESTAMP for current date/time
- Use INTERVAL for date arithmetic
- Use || for string concatenation"""
    elif dialect == "mysql":
        return """- Use LIMIT N for row limits
- Use NOW() or CURDATE() for current date/time
- Use DATE_SUB / DATE_ADD for date arithmetic
- Use CONCAT() for string concatenation"""
    else:
        return """- Use LIMIT N for row limits
- Use datetime('now') for current date/time"""


def build_sql_generation_prompt(
    question: str,
    schema: dict,
    examples: list = None,
    join_paths: str = "",
    glossary_context: str = "",
    column_context: str = "",
    history_context: str = "",
    dialect: str = "sqlite",
    anchor_tables: list = None,
) -> str:
    """
    Build the SQL generation prompt.

    Args:
        question:         the user's natural language question
        schema:           dict with a "tables" key
        examples:         optional list of similar past queries (few-shot)
        join_paths:       optional pre-computed FK join paths
        glossary_context: optional business definitions / custom metrics block
        column_context:   optional column-level RAG results (S5)
        history_context:  optional conversation history for multi-turn (S6)
        dialect:          SQL dialect — 'sqlite', 'mssql', 'postgresql', 'mysql'
        anchor_tables:    list of (table_name, matched_keyword) tuples — tables the
                          pipeline has determined MUST appear in the query
    """
    schema_text = ""
    table_count = len(schema["tables"])

    # Anchor table names (must-use) get priority treatment regardless of table count
    anchor_set = {tbl for tbl, _, _e in anchor_tables} if anchor_tables else set()

    # Tiered schema verbosity:
    # Anchor tables: always full columns + FKs (they are the query target)
    # Non-anchor tables:
    #   ≤4 total: full columns + samples
    #   5-7 total: full columns, no samples
    #   8+ total: 15 cols only, no samples (just enough for JOINs — not the main table)
    include_samples = table_count <= 4
    non_anchor_col_cap = None if table_count <= 7 else 15

    for table_name, info in schema["tables"].items():
        is_anchor = table_name in anchor_set
        if is_anchor:
            # Anchor table: full columns, no cap, no samples (samples waste tokens)
            cols = info["columns"]
            col_str = ", ".join(f"{c['name']} ({c['type']})" for c in cols)
            schema_text += f"\nTable: {table_name}  ← MANDATORY (anchor)\n  Columns: {col_str}\n"
            if info["foreign_keys"]:
                for fk in info["foreign_keys"]:
                    schema_text += f"  FK: {fk['column']} -> {fk['references_table']}.{fk['references_column']}\n"
        else:
            # Non-anchor table: apply column cap, used mainly for JOINs
            col_cap = non_anchor_col_cap
            cols = info["columns"][:col_cap] if col_cap else info["columns"]
            col_str = ", ".join(f"{c['name']} ({c['type']})" for c in cols)
            if col_cap and len(info["columns"]) > col_cap:
                col_str += f" ... (+{len(info['columns']) - col_cap} more)"
            schema_text += f"\nTable: {table_name}\n  Columns: {col_str}\n"
            if info["foreign_keys"]:
                for fk in info["foreign_keys"]:
                    schema_text += f"  FK: {fk['column']} -> {fk['references_table']}.{fk['references_column']}\n"
            if include_samples and info["samples"]:
                schema_text += f"  Sample rows: {json.dumps(info['samples'][:2], default=str)}\n"

    joins_text = ""
    if join_paths:
        joins_text = f"\nVERIFIED JOIN PATHS (use exactly these — do not invent JOIN conditions):\n{join_paths}\n"

    glossary_text = ""
    if glossary_context:
        glossary_text = f"\nBUSINESS DEFINITIONS (formulas defined by the company — use these exactly):\n{glossary_context}\n"

    columns_text = ""
    if column_context:
        columns_text = f"\n{column_context}\n"

    history_text = ""
    if history_context:
        history_text = f"\n{history_context}\n"

    examples_text = ""
    if examples:
        examples_text = "\nSimilar questions answered correctly before:\n"
        for i, ex in enumerate(examples, 1):
            examples_text += f"\n  Example {i}:\n    Question: {ex['question']}\n    SQL: {ex['sql']}\n"

    # Anchor tables — must-use tables identified by keyword matching in the pipeline
    anchor_text = ""
    if anchor_tables:
        lines = []
        for tbl, kw, _enforce in anchor_tables:
            tbl_info = schema.get("tables", {}).get(tbl, {})
            cols = [c["name"] for c in tbl_info.get("columns", [])]
            lines.append(f"  - {tbl}  (triggered by keyword: '{kw}') — key columns: {', '.join(cols[:12])}")
        anchor_text = (
            "\nMANDATORY TABLES — you MUST include ALL of these in your FROM or JOIN clauses:\n"
            + "\n".join(lines)
            + "\n"
            "These were determined by the pipeline matching a keyword in the user's question to a known WMS table. "
            "Ignoring them means your query targets the WRONG data source.\n"
        )

    dialect_name = _dialect_label(dialect)
    dialect_rules = _dialect_rules(dialect)
    today = date.today().isoformat()

    prompt = f"""You are an expert {dialect_name} SQL developer working with a warehouse management system.
Your task: generate a single, precise SQL query that answers the user's question.

DATABASE SCHEMA:
{schema_text}
{joins_text}
{glossary_text}
{columns_text}
{history_text}
{examples_text}
{anchor_text}
STRICT RULES (violating any of these is a failure):
1. TABLE NAMES: Use ONLY the EXACT table names listed in the schema above. Never invent, rename, pluralize, or abbreviate them.
2. COLUMN NAMES: Use ONLY the EXACT column names listed in the schema above. Never guess column names.
3. READ ONLY: Generate only SELECT or WITH...SELECT queries. Never INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE, or any write operation.
4. JOINS: If VERIFIED JOIN PATHS are provided, use them exactly. Never invent JOIN conditions.
5. BUSINESS LOGIC: If BUSINESS DEFINITIONS are provided, apply those exact formulas. Do not modify them.
6. CONVERSATION: If CONVERSATION HISTORY is provided, use it to resolve references like "them", "those", "that", "it", "further", "sort them". Build on previous SQL when the question is a follow-up.
7. COLUMNS: If RELEVANT COLUMNS are provided, prefer those — they were selected by semantic search as most relevant to the question.
8. EXAMPLES: If similar questions are shown above, follow their patterns closely — they are verified correct queries.
9. DATES: Today is {today}. Use this for "today", "this month", "last 30 days", "past week", "this year", etc.
10. OUTPUT: Return ONLY the raw SQL query. No explanations, no markdown fences, no comments, no backticks.

DIALECT RULES ({dialect_name}):
{dialect_rules}

EDGE CASES:
- "least" / "no activity" / "zero" / "never" queries require LEFT JOIN with filters in the ON clause (not WHERE), so rows with zero matches are preserved.
- CTEs (WITH clauses) are allowed when they improve readability.
- If the question cannot be answered with the given schema, return exactly: CANNOT_ANSWER

USER QUESTION: {question}

SQL:"""

    return prompt


def build_sql_retry_prompt(
    question: str,
    schema: dict,
    failed_sql: str,
    error_msg: str,
    join_paths: str = "",
    glossary_context: str = "",
    column_context: str = "",
    history_context: str = "",
    dialect: str = "sqlite",
    correction_hint: str = "",
) -> str:
    """
    Self-correction prompt. Shows the model its failed SQL, the DB error,
    and a schema-aware correction hint pointing at the likely bad identifier.
    """
    schema_text = ""
    for table_name, info in schema["tables"].items():
        cols = ", ".join(f"{c['name']} ({c['type']})" for c in info["columns"])
        schema_text += f"\nTable: {table_name}\n  Columns: {cols}\n"

    joins_text = ""
    if join_paths:
        joins_text = f"\nVERIFIED JOIN PATHS:\n{join_paths}\n"

    glossary_text = ""
    if glossary_context:
        glossary_text = f"\nBUSINESS DEFINITIONS:\n{glossary_context}\n"

    columns_text = ""
    if column_context:
        columns_text = f"\n{column_context}\n"

    history_text = ""
    if history_context:
        history_text = f"\n{history_context}\n"

    hint_text = ""
    if correction_hint:
        hint_text = f"\nCORRECTION HINT:\n{correction_hint}\n"

    dialect_name = _dialect_label(dialect)
    dialect_rules = _dialect_rules(dialect)
    today = date.today().isoformat()

    prompt = f"""Your previous SQL query failed. Fix it using the information below.
Database: {dialect_name}

DATABASE SCHEMA:
{schema_text}
{joins_text}
{glossary_text}
{columns_text}
{history_text}

USER QUESTION: {question}

FAILED SQL:
{failed_sql}

DATABASE ERROR:
{error_msg}
{hint_text}

DIAGNOSIS CHECKLIST — check each one:
1. Does every table name match EXACTLY what's in the schema? (most common error)
2. Does every column name match EXACTLY what's in the schema?
3. Are JOIN conditions correct? (use VERIFIED JOIN PATHS if provided)
4. Is GROUP BY present for every non-aggregated column in SELECT?
5. Is the syntax correct for {dialect_name}? (TOP vs LIMIT, GETDATE vs NOW, etc.)
6. Are string values quoted and numeric values unquoted correctly?

Today's date: {today}

DIALECT RULES ({dialect_name}):
{dialect_rules}

Return ONLY the corrected SQL. No explanation, no markdown.
If the question cannot be answered with this schema, return: CANNOT_ANSWER

FIXED SQL:"""

    return prompt


def build_sql_critic_prompt(
    question: str,
    sql: str,
    schema: dict,
    join_paths: str = "",
    history_context: str = "",
    dialect: str = "sqlite",
    anchor_tables: list = None,
) -> str:
    """
    Critic prompt: a second LLM pass that checks the generated SQL for
    logical AND semantic correctness before execution.
    """
    schema_text = ""
    for table_name, info in schema["tables"].items():
        cols = ", ".join(f"{c['name']} ({c['type']})" for c in info["columns"])
        schema_text += f"\nTable: {table_name}\n  Columns: {cols}\n"

    joins_text = ""
    if join_paths:
        joins_text = f"\nVERIFIED JOIN PATHS:\n{join_paths}\n"

    history_text = ""
    if history_context:
        history_text = f"\n{history_context}\n"

    # Build anchor block — tables the pipeline KNOWS must be in this query
    anchor_text = ""
    if anchor_tables:
        anchor_lines = []
        for tbl, reason, _enforce in anchor_tables:
            tbl_info = schema.get("tables", {}).get(tbl, {})
            cols = [c["name"] for c in tbl_info.get("columns", [])]
            anchor_lines.append(
                f"  - {tbl} (matched keyword: '{reason}') | key columns: {', '.join(cols[:10])}"
            )
        anchor_text = (
            "\nANCHOR TABLES (pipeline-determined — these MUST appear in the SQL):\n"
            + "\n".join(anchor_lines)
            + "\n"
        )

    dialect_name = _dialect_label(dialect)

    prompt = f"""You are a SQL logic reviewer for {dialect_name}. Your ONLY job: check if this SQL correctly answers the question.

DATABASE SCHEMA:
{schema_text}
{joins_text}
{history_text}{anchor_text}
USER QUESTION: {question}

SQL TO REVIEW:
{sql}

CHECK THESE SPECIFIC BUGS:

1. LEFT JOIN + WHERE TRAP: If a WHERE clause filters on a column from the RIGHT side of a LEFT JOIN, it silently converts to an INNER JOIN (NULL rows are dropped). For "least", "zero", "no activity", "never used", or "fewest" queries, date/status filters MUST be in the ON clause, not WHERE.

2. AGGREGATION DIRECTION: "least"/"minimum"/"fewest" → ORDER BY ASC. "most"/"maximum"/"highest" → ORDER BY DESC. Verify the direction matches the question.

3. ZERO-COUNT LOGIC: "which X have NO Y" means including X with zero Y matches. This requires LEFT JOIN + WHERE right_table.key IS NULL, or LEFT JOIN + COUNT with COALESCE.

4. MISSING GROUP BY: Any SELECT with both aggregated (COUNT/SUM/AVG) and non-aggregated columns needs GROUP BY on the non-aggregated columns.

5. SCHEMA MISMATCH: Verify every table and column in the SQL exists in the schema above.

6. WRONG TABLE: Does the SQL query the correct table for what the user asked? If the user asked about putaway records, the SQL must use tblputawayline/tblputawayheader — NOT tblpreinboundline or any unrelated table. If CONVERSATION HISTORY is provided and the question is a follow-up ("show those", "for a month", "sort them"), the SQL MUST use the SAME primary table as the previous turn's SQL. Switching tables on a follow-up is ALWAYS wrong.

7. WRONG TOPIC: Read the question carefully. Does the SQL answer what was actually asked, or does it answer a different question entirely? A query about "putaway records" must not return "inbound records".

8. ANCHOR TABLE VIOLATION: If ANCHOR TABLES are listed above, every one of them MUST appear in the SQL's FROM or JOIN clauses. The anchor table was determined by matching a keyword in the user's question — ignoring it means the SQL is querying the wrong data source entirely. If any anchor table is missing, respond with FIXED and rewrite the SQL to use the correct anchor table(s). Also verify the SQL references at least one of the anchor table's key columns listed — if it uses columns that don't exist in that table, treat it as a SCHEMA MISMATCH (rule 5).

RESPOND WITH EXACTLY ONE OF:
- VALID (if the SQL is logically correct AND answers the right question)
- FIXED
<corrected SQL only, nothing else>"""

    return prompt


def build_sqlcoder_retry_prompt(
    question: str,
    schema: dict,
    failed_sql: str,
    error_msg: str,
    join_paths: str = "",
    glossary_context: str = "",
    column_context: str = "",
    history_context: str = "",
    dialect: str = "sqlite",
    correction_hint: str = "",
) -> str:
    """
    Retry prompt for sqlcoder. A different model takes over after mistral fails.
    Packages: the original question, mistral's broken SQL, the DB error,
    RAG tables/columns, FK paths, glossary — everything sqlcoder needs to
    generate a corrected query from scratch.
    """
    schema_text = ""
    for table_name, info in schema["tables"].items():
        cols = ", ".join(f"{c['name']} ({c['type']})" for c in info["columns"])
        schema_text += f"\nTable: {table_name}\n  Columns: {cols}\n"
        if info["foreign_keys"]:
            for fk in info["foreign_keys"]:
                schema_text += f"  FK: {fk['column']} -> {fk['references_table']}.{fk['references_column']}\n"

    joins_text = ""
    if join_paths:
        joins_text = f"\nVERIFIED JOIN PATHS:\n{join_paths}\n"

    glossary_text = ""
    if glossary_context:
        glossary_text = f"\nBUSINESS DEFINITIONS:\n{glossary_context}\n"

    columns_text = ""
    if column_context:
        columns_text = f"\n{column_context}\n"

    history_text = ""
    if history_context:
        history_text = f"\n{history_context}\n"

    hint_text = ""
    if correction_hint:
        hint_text = f"\nCORRECTION HINT:\n{correction_hint}\n"

    dialect_name = _dialect_label(dialect)
    dialect_rules = _dialect_rules(dialect)
    today = date.today().isoformat()

    prompt = f"""You are a SQL repair specialist for {dialect_name}. A query failed. Your job: make the MINIMUM targeted fix to the SQL below.

REPAIR RULES (follow strictly):
- If the error is a column error (Invalid column name / 42S22): fix ONLY that column. Keep the same tables, same structure, same logic.
- If the error is a table error (Invalid object name): fix ONLY that table name.
- Do NOT restructure, rewrite, or rebuild the query.
- Do NOT switch tables unless the error explicitly says a table does not exist.
- Do NOT invent column or table names — only use names from the DATABASE SCHEMA below.

DATABASE SCHEMA:
{schema_text}
{joins_text}
{glossary_text}
{columns_text}
{history_text}

USER QUESTION: {question}

PREVIOUS ATTEMPT (FAILED):
{failed_sql}

DATABASE ERROR:
{error_msg}
{hint_text}

Today's date: {today}

DIALECT RULES ({dialect_name}):
{dialect_rules}

Fix the specific error above. Change as little as possible. Return ONLY the corrected SQL, no explanation, no markdown.
If truly cannot be answered with the given schema, return: CANNOT_ANSWER

SQL:"""

    return prompt


def build_response_polish_prompt(question: str, sql: str, result: list) -> str:
    result_preview = result[:20] if len(result) > 20 else result
    result_note = f"\n(Showing first 20 of {len(result)} rows)" if len(result) > 20 else ""

    prompt = f"""You are a data analyst assistant. A user asked a question about their warehouse data, and we ran a SQL query to get the answer. Write a clear, natural response.

QUESTION: {question}

SQL THAT RAN: {sql}

DATA RETURNED: {json.dumps(result_preview, default=str)}{result_note}

RESPONSE GUIDELINES:
- Lead with the answer, not a preamble. "You have 5 customers" not "Based on the data..."
- If the result is a single number, state it directly with context.
- If the result is a list, mention the total count and highlight the top items.
- If the result is empty, say "No matching records found" with a brief suggestion.
- Keep it to 1-3 sentences. Be concise.
- Never show or mention the SQL query.
- Never say "based on the query" or "according to the data".
- Use natural business language, not technical jargon.

ANSWER:"""

    return prompt


def build_enrichment_prompt(table_name: str, columns: list, samples: list) -> str:
    cols_text = ", ".join(f"{c['name']} ({c['type']})" for c in columns)
    prompt = f"""Write a precise description of this database table for use in semantic search. Your description must be SPECIFIC enough to distinguish this table from all other tables in a 260-table warehouse management system.

Table: {table_name}
Columns: {cols_text}
Sample data: {json.dumps(samples[:3], default=str)}

REQUIREMENTS:
- State the exact business process this table tracks (e.g. "goods receipt", "putaway", "picking", "outbound delivery")
- State whether this is a header or line table, and what each row represents
- Include key column meanings that distinguish this table
- Look at sample data to identify real content patterns
- Do NOT start with "Here is" or "This table stores information about"
- Do NOT use generic descriptions that could apply to multiple tables

FORMAT:
TABLE: <2-3 specific, distinctive sentences>
COLUMNS:
- <column>: <meaning>
...
"""
    return prompt


def strip_enrichment_preamble(text: str) -> str:
    """
    Strip common LLM preambles from enrichment output.
    Cleaner descriptions = better vector matches.
    """
    preambles = [
        r"^here is the description[:\s]*",
        r"^here's the description[:\s]*",
        r"^the description[:\s]*",
        r"^description[:\s]*",
        r"^this table[:\s]*",
    ]
    cleaned = text.strip()
    for pattern in preambles:
        cleaned = re.sub(pattern, "", cleaned, count=1, flags=re.IGNORECASE).strip()
    return cleaned


if __name__ == "__main__":
    fake_schema = {
        "tables": {
            "customers": {
                "columns": [{"name": "id", "type": "INT"}, {"name": "name", "type": "VARCHAR"}],
                "foreign_keys": [],
                "samples": [{"id": 1, "name": "Test"}],
            }
        }
    }

    fake_examples = [{"question": "How many customers?", "sql": "SELECT COUNT(*) FROM customers"}]
    fake_joins = "orders.customer_id = customers.id"
    fake_history = "CONVERSATION HISTORY:\n  Turn 1:\n    Question: Show customers in Chennai\n    SQL: SELECT * FROM customers WHERE city = 'Chennai'"

    print("=" * 60)
    print("Generation prompt (mssql dialect):")
    print("=" * 60)
    print(build_sql_generation_prompt(
        "Now sort them by name", fake_schema,
        examples=fake_examples,
        join_paths=fake_joins,
        history_context=fake_history,
        dialect="mssql",
    ))

    print("\n" + "=" * 60)
    print("Retry prompt with correction hint:")
    print("=" * 60)
    print(build_sql_retry_prompt(
        question="How many orders?",
        schema=fake_schema,
        failed_sql="SELECT COUNT(*) FROM order",
        error_msg="no such table: order",
        dialect="sqlite",
        correction_hint="You referenced 'order', which doesn't exist. Closest real names: orders.",
    ))

    print("\n" + "=" * 60)
    print("Preamble stripping test:")
    print("=" * 60)
    tests = [
        "Here is the description: This table stores customer data.",
        "This table stores order records with dates and amounts.",
        "Description: Products catalog with pricing info.",
    ]
    for t in tests:
        print(f"  IN:  {t}")
        print(f"  OUT: {strip_enrichment_preamble(t)}")
        print()
