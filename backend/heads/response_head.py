"""
response_head.py — Head 2: turns raw SQL results into a friendly answer.

Takes: the original question, the SQL that ran, and the raw result rows.
Returns: a natural language answer the user actually wants to read.

Uses a different model than Head 1 if you want — typically a smarter/bigger
one because quality matters more than speed here (runs once per query).
"""

import sys
from pathlib import Path

from backend.llm.ollama_client import generate
from backend.llm.prompt_builder import build_response_polish_prompt


# Use the same model as Head 1 — fits in 16GB RAM without swap issues.
# Later, on a beefier machine, you can swap this to mistral-nemo:12b or larger.
RESPONSE_MODEL = "llama3.1:8b"


def polish(question: str, sql: str, result: list) -> str:
    """
    Turn raw result rows into a natural language answer.

    Args:
        question: the original user question
        sql: the SQL query that ran
        result: list of dict rows from the DB

    Returns:
        A friendly natural language answer.
    """
    # Edge case: empty result — handle without burning an LLM call
    if not result:
        return "No matching records were found for your question."

    # Edge case: single value (like COUNT or SUM) — also no LLM needed
    if len(result) == 1 and len(result[0]) == 1:
        key = list(result[0].keys())[0]
        value = result[0][key]
        # Still send to LLM for a nice sentence, but the prompt will be tiny

    # General case: send to LLM for polishing
    prompt = build_response_polish_prompt(question, sql, result)
    answer = generate(prompt, model=RESPONSE_MODEL)

    return answer.strip()


if __name__ == "__main__":
    # Import Head 1 so we can do the full pipeline test
    from backend.heads.query_head import ask

    questions = [
        "How many customers do we have?",
        "Who are the customers in Chennai?",
        "What is the total revenue from all orders?",
        "Which product has been ordered the most times?",
    ]

    for q in questions:
        print(f"\n{'=' * 60}")
        print(f"❓ Question: {q}")
        print(f"{'=' * 60}")

        # Head 1: get the SQL and run it
        head1 = ask(q)

        if not head1["ok"]:
            print(f"❌ {head1['user_message']}")
            continue

        print(f"📝 SQL: {head1['sql']}")

        # Head 2: polish the result
        print("💭 Polishing answer...")
        answer = polish(q, head1["sql"], head1["result"])
        print(f"💬 {answer}")
