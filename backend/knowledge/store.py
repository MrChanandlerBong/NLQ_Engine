"""
store.py — Knowledge store with table-level AND column-level RAG.

Embedding backend: nomic-embed-text via Ollama.
Vector backend:    Qdrant (local/embedded mode — no server needed).

Why Qdrant over ChromaDB:
  - No corruption on mid-write process kills (WAL-based persistence)
  - Faster re-indexing: delete_collection + create is atomic, no row-by-row delete
  - Native payload filtering (future: filter by warehouse, plant, etc.)
  - Scales cleanly to 18k+ column vectors without perf degradation
  - Built-in score thresholds on search (cosine similarity, not L2 distance)

Migration notes:
  - ChromaDB used L2 distance (lower = more relevant)
  - Qdrant uses cosine similarity (higher = more relevant, range 0–1)
  - retrieve_relevant_columns returns "distance" as (1 - cosine_score) for
    backward compatibility with format_columns_for_prompt display
  - retrieve_training_examples uses cosine score directly (was: 1 - L2/2)
  - chroma_data/ directory is no longer used; data lives in qdrant_data/
  - External API is identical — no changes to routes.py, query_head.py,
    or training_runner.py

Three Qdrant collections:
  1. table_descriptions  — embeds enriched table descriptions
  2. column_descriptions — embeds individual column metadata
  3. training_pairs      — embeds curated question→SQL examples for few-shot RAG

Usage:
  # During setup (/connect or /learn):
  index_descriptions(enrichment)
  index_columns(schema, enrichment)
  index_training_pairs(pairs)

  # During query (/ask):
  tables  = retrieve_relevant_tables(question, top_k=5)
  columns = retrieve_relevant_columns(question, top_k=10)
  examples = retrieve_training_examples(question, top_k=3)
"""

import uuid
import json
import requests
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

# ── CONFIG ────────────────────────────────────────────────────────────────────
QDRANT_DIR          = Path(__file__).parent / "qdrant_data"
OLLAMA_URL          = "http://localhost:11434"
EMBEDDING_MODEL     = "nomic-embed-text"
EMBEDDING_DIM       = 768                     # nomic-embed-text output dim
TABLE_COLLECTION    = "table_descriptions"
COLUMN_COLLECTION   = "column_descriptions"
TRAINING_COLLECTION = "training_pairs"

EMBED_BATCH_SIZE = 32   # max texts per Ollama /api/embed call

_qdrant_client = None


def _embed(texts: list[str]) -> list[list[float]]:
    """
    Embed a list of texts using nomic-embed-text via Ollama.

    Ollama's /api/embed endpoint accepts a list of inputs and returns
    a list of float vectors in the same order.
    """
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
    if not response.ok:
        print("OLLAMA ERROR BODY:", response.text)
    response.raise_for_status()
    data = response.json()

    embeddings = data.get("embeddings") or data.get("embedding")

    # Fallback: single string input returns a flat list, not nested
    if embeddings and isinstance(embeddings[0], float):
        embeddings = [embeddings]

    return embeddings


def _embed_one(text: str) -> list[float]:
    """Embed a single string. Convenience wrapper around _embed."""
    return _embed([text])[0]


def _embed_batched(texts: list[str], batch_size: int = EMBED_BATCH_SIZE) -> list[list[float]]:
    """
    Embed a large list of texts in safe-sized batches.

    Ollama's /api/embed will return HTTP 400 if the combined token count
    of the batch exceeds the model's context window.  Chunking keeps
    each request within limits.
    """
    if not texts:
        return []

    all_embeddings = []
    total = len(texts)

    for start in range(0, total, batch_size):
        chunk = texts[start : start + batch_size]
        end   = min(start + batch_size, total)
        print(f"   📦 Embedding batch {start+1}-{end} / {total}...")
        all_embeddings.extend(_embed(chunk))

    return all_embeddings


# ── QDRANT CLIENT ────────────────────────────────────────────────────────────

def _get_client() -> QdrantClient:
    """Get the Qdrant local/embedded client (once)."""
    global _qdrant_client
    if _qdrant_client is None:
        QDRANT_DIR.mkdir(parents=True, exist_ok=True)
        _qdrant_client = QdrantClient(path=str(QDRANT_DIR))
    return _qdrant_client


def _ensure_collection(name: str) -> None:
    """Create collection if it doesn't exist."""
    client = _get_client()
    if not client.collection_exists(name):
        client.create_collection(
            name,
            vectors_config=VectorParams(
                size=EMBEDDING_DIM,
                distance=Distance.COSINE,
            ),
        )


def _recreate_collection(name: str) -> None:
    """
    Drop and recreate a collection (atomic reindex).

    This is the Qdrant equivalent of ChromaDB's delete-all-ids pattern,
    but faster and corruption-safe.
    """
    client = _get_client()
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config=VectorParams(
            size=EMBEDDING_DIM,
            distance=Distance.COSINE,
        ),
    )


def _deterministic_id(namespace: str, key: str) -> str:
    """
    Generate a deterministic UUID from a namespace + key.

    Same input always produces the same UUID — so re-indexing the same
    data doesn't create duplicates.  Uses UUID5 (SHA-1 based).
    """
    ns = uuid.uuid5(uuid.NAMESPACE_DNS, namespace)
    return str(uuid.uuid5(ns, key))


# ── TABLE-LEVEL RAG ───────────────────────────────────────────────────────────

def index_descriptions(enrichment: dict) -> None:
    """
    Embed all table descriptions and store them in Qdrant.

    Args:
        enrichment: dict mapping table_name -> description text
                    (loaded from schema_enrichment.json)
    """
    _recreate_collection(TABLE_COLLECTION)
    client = _get_client()

    table_names  = list(enrichment.keys())
    descriptions = list(enrichment.values())

    print(f"📥 Embedding {len(table_names)} table descriptions via {EMBEDDING_MODEL}...")
    embeddings = _embed_batched(descriptions)

    points = [
        PointStruct(
            id=_deterministic_id("table", name),
            vector=emb,
            payload={"table_name": name, "document": desc},
        )
        for name, desc, emb in zip(table_names, descriptions, embeddings)
    ]

    client.upsert(TABLE_COLLECTION, points=points)
    print(f"✅ Indexed {len(table_names)} table descriptions.")


def retrieve_relevant_tables(question: str, top_k: int = 5) -> list[str]:
    """
    Given a user question, return the most relevant table names.

    Returns:
        list of table name strings, ordered by relevance (best first)
    """
    _ensure_collection(TABLE_COLLECTION)
    client = _get_client()

    count = client.count(TABLE_COLLECTION).count
    if count == 0:
        return []

    question_embedding = _embed_one(question)
    results = client.query_points(
        TABLE_COLLECTION,
        query=question_embedding,
        limit=min(top_k, count),
        with_payload=True,
    )

    return [p.payload["table_name"] for p in results.points]


# ── COLUMN-LEVEL RAG ──────────────────────────────────────────────────────────

def _build_column_text(table_name: str, col: dict, table_desc: str, samples: list) -> str:
    """
    Build rich embedding text for a single column.

    Three layers of context:
      1. Identity:  table.column (TYPE)
      2. Domain:    first 300 chars of parent table's enriched description
      3. Examples:  up to 5 unique sample values from crawled data
    """
    col_name = col["name"]
    col_type = col.get("type", "UNKNOWN")

    # Layer 1: identity
    text = f"{table_name}.{col_name} ({col_type})"

    # Layer 2: domain context
    if table_desc:
        trimmed = table_desc[:300].strip()
        text += f" — Column '{col_name}' in the '{table_name}' table. {trimmed}"

    # Layer 3: sample values (capped at 80 chars each)
    if samples:
        unique_vals = set()
        for row in samples:
            val = row.get(col_name)
            if val is not None:
                truncated = str(val)[:80]
                unique_vals.add(truncated)
            if len(unique_vals) >= 5:
                break
        if unique_vals:
            text += f"\nSample values: {', '.join(sorted(unique_vals))}"

    return text


def _build_column_id(table_name: str, col_name: str) -> str:
    """Format: 'table_name.column_name'"""
    return f"{table_name}.{col_name}"


def index_columns(schema: dict, enrichment: dict) -> None:
    """
    Embed all columns from all tables and store them in Qdrant.

    Args:
        schema:     the full crawled schema from schema_crawler.crawl_schema()
        enrichment: dict mapping table_name -> description text
    """
    _recreate_collection(COLUMN_COLLECTION)
    client = _get_client()

    ids       = []
    documents = []

    for table_name, table_info in schema["tables"].items():
        table_desc = enrichment.get(table_name, "")
        samples    = table_info.get("samples", [])

        for col in table_info["columns"]:
            col_id   = _build_column_id(table_name, col["name"])
            col_text = _build_column_text(table_name, col, table_desc, samples)
            ids.append(col_id)
            documents.append(col_text)

    if not ids:
        print("⚠️  No columns found to index.")
        return

    print(f"📥 Embedding {len(ids)} column descriptions via {EMBEDDING_MODEL}...")
    embeddings = _embed_batched(documents)

    points = [
        PointStruct(
            id=_deterministic_id("column", col_id),
            vector=emb,
            payload={
                "column_id": col_id,
                "table":     col_id.split(".", 1)[0],
                "column":    col_id.split(".", 1)[1] if "." in col_id else col_id,
                "document":  doc,
            },
        )
        for col_id, doc, emb in zip(ids, documents, embeddings)
    ]

    # Qdrant upsert handles large batches fine, but chunk to avoid
    # memory spikes with 18k+ points
    UPSERT_BATCH = 500
    for start in range(0, len(points), UPSERT_BATCH):
        batch = points[start : start + UPSERT_BATCH]
        client.upsert(COLUMN_COLLECTION, points=batch)

    print(f"✅ Indexed {len(ids)} column descriptions across {len(schema['tables'])} tables.")


def retrieve_relevant_columns(question: str, top_k: int = 10) -> list[dict]:
    """
    Given a user question, return the most relevant columns.

    Returns:
        list of dicts, each with:
          - "column_id": "table_name.column_name"
          - "table":     "table_name"
          - "column":    "column_name"
          - "score":     float (lower = more relevant — converted from cosine
                         for backward compat with format_columns_for_prompt)
          - "document":  the embedded text
    """
    _ensure_collection(COLUMN_COLLECTION)
    client = _get_client()

    count = client.count(COLUMN_COLLECTION).count
    if count == 0:
        return []

    question_embedding = _embed_one(question)
    results = client.query_points(
        COLUMN_COLLECTION,
        query=question_embedding,
        limit=min(top_k, count),
        with_payload=True,
    )

    columns = []
    for point in results.points:
        columns.append({
            "column_id": point.payload["column_id"],
            "table":     point.payload["table"],
            "column":    point.payload["column"],
            # Convert cosine similarity (higher=better) to pseudo-distance
            # (lower=better) so format_columns_for_prompt display stays the same
            "score":     round(1.0 - point.score, 4),
            "document":  point.payload["document"],
        })

    return columns


def format_columns_for_prompt(columns: list[dict]) -> str:
    """
    Format retrieved columns into a block that gets injected into the LLM prompt.

    Example output:
        RELEVANT COLUMNS (ranked by relevance to the question):
        1. tblputawayline.cnf_st_bin (distance: 0.182)
        2. tblstoragebin.st_bin (distance: 0.213)
    """
    if not columns:
        return ""

    lines = ["RELEVANT COLUMNS (ranked by relevance to the question):"]
    for i, col in enumerate(columns, 1):
        lines.append(f"  {i}. {col['column_id']} (distance: {col['score']:.3f})")

    return "\n".join(lines)


# ── TRAINING PAIRS RAG ────────────────────────────────────────────────────────

def index_training_pairs(pairs: list[dict]) -> None:
    """
    Embed curated training pairs into a dedicated Qdrant collection.

    Args:
        pairs: list of dicts, each with "natural", "sql", and optionally "note".
               Only pairs that passed DB validation should be indexed.
    """
    if not pairs:
        print("⚠️  No training pairs to index.")
        return

    _recreate_collection(TRAINING_COLLECTION)
    client = _get_client()

    ids       = []
    documents = []
    payloads  = []

    for i, pair in enumerate(pairs):
        pair_id  = f"tp_{i:03d}"
        doc_text = pair["natural"]
        if pair.get("note"):
            doc_text += f" ({pair['note']})"

        ids.append(pair_id)
        documents.append(doc_text)
        payloads.append({
            "natural": pair["natural"],
            "sql":     pair["sql"],
            "note":    pair.get("note", ""),
            "source":  "training_pair",
        })

    print(f"📥 Embedding {len(ids)} training pairs via {EMBEDDING_MODEL}...")
    embeddings = _embed_batched(documents)

    points = [
        PointStruct(
            id=_deterministic_id("training", pair_id),
            vector=emb,
            payload=payload,
        )
        for pair_id, emb, payload in zip(ids, embeddings, payloads)
    ]

    client.upsert(TRAINING_COLLECTION, points=points)
    print(f"✅ Indexed {len(ids)} training pairs into Qdrant.")


def retrieve_training_examples(question: str, top_k: int = 3) -> list[dict]:
    """
    Retrieve the most relevant curated training pairs for a question.

    Returns:
        list of dicts with "question", "sql", "similarity", "note"
        Ordered by relevance (closest first).
    """
    _ensure_collection(TRAINING_COLLECTION)
    client = _get_client()

    count = client.count(TRAINING_COLLECTION).count
    if count == 0:
        return []

    question_embedding = _embed_one(question)
    results = client.query_points(
        TRAINING_COLLECTION,
        query=question_embedding,
        limit=min(top_k, count),
        with_payload=True,
        # Qdrant cosine score: 1.0 = identical, 0.0 = orthogonal
        # Old threshold was similarity >= 0.3 (from ChromaDB L2 conversion)
        # Cosine score maps directly to similarity, so same threshold works
        score_threshold=0.3,
    )

    examples = []
    for point in results.points:
        examples.append({
            "question":   point.payload["natural"],
            "sql":        point.payload["sql"],
            "note":       point.payload.get("note", ""),
            "similarity": round(point.score, 3),
            "source":     "training_pair",
        })

    return examples


# ── TEST HARNESS ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    print(f"🔌 Testing nomic-embed-text via Ollama at {OLLAMA_URL}")
    print(f"   + Qdrant local storage at {QDRANT_DIR}")
    print(f"   Make sure Ollama is running and nomic-embed-text is pulled.")
    print(f"   Pull command: ollama pull nomic-embed-text\n")

    try:
        test_emb = _embed_one("test sentence")
        print(f"✅ Embedding OK — vector dim: {len(test_emb)}")
    except Exception as e:
        print(f"❌ Embedding failed: {e}")
        print("   Is Ollama running? Did you run: ollama pull nomic-embed-text ?")
        sys.exit(1)

    enrichment = {
        "tblgrheader":      "Goods Receipt header table. Tracks GR transactions, SAP push status, inbound order reference numbers.",
        "tblputawayline":   "Putaway line table. Tracks individual putaway operations, confirmed storage bin, putaway quantity, created-on timestamp.",
        "tblpickupline":    "Pickup/picking line table. Tracks individual pick operations, assigned picker, allocated quantity, pick status.",
        "tblinboundheader": "Inbound header table. Tracks confirmed inbound orders. status_id=24 means confirmed.",
        "tbloutboundheader":"Outbound header table. Tracks delivered outbound orders. status_id=59 means delivered.",
    }

    index_descriptions(enrichment)

    test_questions = [
        "How many goods receipts were processed today?",
        "Which storage bins had the most putaway activity?",
        "Show me confirmed inbound orders",
        "List failed outbound deliveries",
        "Who picked the most items this week?",
    ]

    print("\n" + "=" * 60)
    print("🔍 TABLE RETRIEVAL TEST")
    print("=" * 60)
    for q in test_questions:
        tables = retrieve_relevant_tables(q, top_k=3)
        print(f"❓ {q}")
        print(f"   → {tables}\n")
