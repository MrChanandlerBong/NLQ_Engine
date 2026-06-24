"""
usage_tracker.py — logs every successful query + retrieves similar past queries.

Two jobs:
  1. Log: after every successful query, store question + SQL + row count.
  2. Retrieve: given a new question, find the most similar past questions
     and return their SQL as few-shot examples for the prompt.

Embedding: nomic-embed-text via Ollama (same as store.py — no sentence-transformers).
"""

import sys
import json
import numpy as np
from pathlib import Path
from datetime import datetime, timezone

import requests
from sqlalchemy import create_engine, text

# ── Config ────────────────────────────────────────────────────────────────────
LOG_DB_PATH = Path(__file__).parent / "usage_log.db"
LOG_DB_URL = f"sqlite:///{LOG_DB_PATH}"

OLLAMA_URL = "http://localhost:11434"
EMBEDDING_MODEL = "nomic-embed-text"


# ── Embedding (nomic via Ollama) ──────────────────────────────────────────────

def _embed(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts using nomic-embed-text via Ollama."""
    if not texts:
        return []
    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBEDDING_MODEL,
            "input": texts,
            "options": {"num_ctx": 8192},
        },
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()
    embeddings = data.get("embeddings") or data.get("embedding")
    if embeddings and isinstance(embeddings[0], float):
        embeddings = [embeddings]
    return embeddings


# ── DB helpers ────────────────────────────────────────────────────────────────

def _get_engine():
    return create_engine(LOG_DB_URL)


def _ensure_table():
    """Create the log table the first time we run."""
    engine = _get_engine()
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS query_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                sql TEXT NOT NULL,
                row_count INTEGER,
                created_at TEXT NOT NULL
            )
        """))


def log_query(question: str, sql: str, row_count: int) -> None:
    """Record a successful query in the log."""
    _ensure_table()
    engine = _get_engine()
    with engine.begin() as conn:
        conn.execute(
            text("""
                INSERT INTO query_log (question, sql, row_count, created_at)
                VALUES (:q, :s, :rc, :t)
            """),
            {
                "q": question,
                "s": sql,
                "rc": row_count,
                "t": datetime.now(timezone.utc).isoformat(),
            },
        )


def get_recent(limit: int = 10) -> list[dict]:
    """Get the most recent N queries."""
    _ensure_table()
    engine = _get_engine()
    with engine.connect() as conn:
        result = conn.execute(
            text("SELECT question, sql, row_count, created_at FROM query_log ORDER BY id DESC LIMIT :n"),
            {"n": limit},
        )
        return [dict(row._mapping) for row in result]


def count_logged() -> int:
    """How many queries have we logged total?"""
    _ensure_table()
    engine = _get_engine()
    with engine.connect() as conn:
        result = conn.execute(text("SELECT COUNT(*) AS c FROM query_log"))
        return result.scalar() or 0


def get_all_queries() -> list[dict]:
    """Get every logged query (question + sql). Used by the similarity search."""
    _ensure_table()
    engine = _get_engine()
    with engine.connect() as conn:
        result = conn.execute(
            text("SELECT question, sql, row_count FROM query_log ORDER BY id DESC")
        )
        return [dict(row._mapping) for row in result]


def get_similar_queries(question: str, top_k: int = 3) -> list[dict]:
    """
    Find the most similar past queries to the given question.

    Uses nomic-embed-text via Ollama to embed questions and compute
    cosine similarity. Returns the top-k most similar ones.
    """
    all_queries = get_all_queries()
    if not all_queries:
        return []

    # Deduplicate by question text
    seen = set()
    unique_queries = []
    for q in all_queries:
        if q["question"] not in seen:
            seen.add(q["question"])
            unique_queries.append(q)

    # Embed the incoming question and all past questions in one call
    past_questions = [q["question"] for q in unique_queries]
    all_texts = [question] + past_questions

    try:
        embeddings = np.array(_embed(all_texts))
    except Exception as e:
        print(f"   ⚠️  Usage tracker embedding failed ({e}), skipping similar queries")
        return []

    # Cosine similarity
    query_vec = embeddings[0]
    past_vecs = embeddings[1:]

    query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
    past_norms = past_vecs / (np.linalg.norm(past_vecs, axis=1, keepdims=True) + 1e-10)
    similarities = past_norms @ query_norm

    # Rank by similarity, take top_k
    ranked_indices = np.argsort(similarities)[::-1][:top_k]

    results = []
    for idx in ranked_indices:
        sim = float(similarities[idx])
        if sim < 0.3:
            continue
        results.append({
            "question": unique_queries[idx]["question"],
            "sql": unique_queries[idx]["sql"],
            "similarity": round(sim, 3),
        })

    return results


if __name__ == "__main__":
    print(f"📊 Total queries logged: {count_logged()}")

    if count_logged() == 0:
        print("\n📝 Logging test queries for demo...")
        log_query("How many customers do we have?", "SELECT COUNT(*) FROM customers", 1)
        log_query("Customers in Chennai", "SELECT name FROM customers WHERE city='Chennai'", 2)
        log_query("Total revenue", "SELECT SUM(total) FROM orders", 1)
        print(f"   Logged {count_logged()} queries.")

    print("\n🔍 Testing similar query retrieval (nomic-embed-text):")
    test_questions = [
        "How many customers are there?",
        "Show me revenue numbers",
        "What's the weather like?",
    ]

    for q in test_questions:
        similar = get_similar_queries(q, top_k=3)
        print(f"\n  ❓ {q}")
        if similar:
            for s in similar:
                print(f"     → [{s['similarity']:.2f}] {s['question']}")
        else:
            print("     → No similar queries found")
