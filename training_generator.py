"""
training_generator.py — Automated training pair bootstrap pipeline.

Generates high-quality question→SQL pairs from four knowledge sources,
validates each against the live DB, deduplicates via embedding similarity,
and merges the results into training_pairs.json.

Sources
-------
  schema    — Per-table pairs from schema + enrichment descriptions
  glossary  — Variations per business term/formula in glossary.json
  graph     — Multi-join pairs from FK relationships (includes LEFT JOIN patterns)
  web       — WMS industry terminology fetched via DuckDuckGo, mapped to schema

Embedding
---------
  Uses nomic-embed-text via Ollama for deduplication (same model as store.py).
  No sentence-transformers dependency here.

Usage
-----
  # Full bootstrap (all sources, run once):
  python training_generator.py --db-url "mssql+pyodbc://..." --all

  # Individual sources:
  python training_generator.py --db-url "mssql+pyodbc://..." --source schema
  python training_generator.py --db-url "mssql+pyodbc://..." --source glossary
  python training_generator.py --db-url "mssql+pyodbc://..." --source graph
  python training_generator.py --db-url "mssql+pyodbc://..." --source web

  # Dry run (generate + validate but do NOT write):
  python training_generator.py --db-url "mssql+pyodbc://..." --all --dry-run

  # Looser dedup (keep more variety):
  python training_generator.py --db-url "mssql+pyodbc://..." --all --dedup-threshold 0.88

After running, re-index into ChromaDB:
  python training_runner.py --db-url "mssql+pyodbc://..."
"""

import re
import sys
import json
import time
import argparse
import urllib.request
import urllib.parse
import urllib.error
from pathlib import Path

import requests

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from backend.core.db_connector       import run_query, set_db_url
from backend.core.schema_crawler     import crawl_schema
from backend.core.relation_builder   import build_graph, find_join_paths_for_tables, format_joins_for_prompt
from backend.core.glossary_loader    import load_glossary
from backend.llm.ollama_client       import generate, is_ollama_running

# ── Config ────────────────────────────────────────────────────────────────────
TRAINING_PAIRS_PATH = ROOT / "backend" / "core" / "training_pairs.json"
ENRICHMENT_PATH     = ROOT / "backend" / "core" / "schema_enrichment.json"

OLLAMA_URL        = "http://localhost:11434"
EMBEDDING_MODEL   = "nomic-embed-text"   # same as store.py
GENERATOR_MODEL   = "mistral-nemo:12b"   # used to generate pairs

DEDUP_THRESHOLD   = 0.92   # cosine similarity above this = duplicate
PAIRS_PER_TABLE   = 8      # target pairs per schema source call
PAIRS_PER_TERM    = 5      # target pairs per glossary term
PAIRS_PER_JOIN    = 4      # target pairs per FK table pair
PAIRS_PER_WEB     = 6      # target pairs per web concept

# WMS industry terms to search for
WMS_SEARCH_TERMS = [
    "warehouse productivity report KPI metrics",
    "WMS putaway efficiency calculation formula",
    "warehouse picking rate performance metrics",
    "SAP WM standard reports list warehouse",
    "warehouse bin utilization report definition",
    "inbound outbound throughput warehouse KPI",
    "warehouse receiving efficiency metrics formula",
    "cycle count accuracy warehouse definition",
    "warehouse order fulfillment rate calculation",
    "WMS stock accuracy inventory KPI",
]


# ── Embedding (nomic via Ollama) ──────────────────────────────────────────────

def _embed(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts using nomic-embed-text via Ollama."""
    if not texts:
        return []
    resp = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBEDDING_MODEL, "input": texts},
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    embeddings = data.get("embeddings") or data.get("embedding")
    if embeddings and isinstance(embeddings[0], float):
        embeddings = [embeddings]
    return embeddings


def _cosine(a: list[float], b: list[float]) -> float:
    dot   = sum(x * y for x, y in zip(a, b))
    mag_a = sum(x * x for x in a) ** 0.5
    mag_b = sum(x * x for x in b) ** 0.5
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


# ── Deduplication ─────────────────────────────────────────────────────────────

def _dedup(
    new_pairs: list[dict],
    existing_pairs: list[dict],
    threshold: float = DEDUP_THRESHOLD,
) -> list[dict]:
    """
    Drop new pairs whose natural question is too similar to existing ones.
    Uses nomic-embed-text cosine similarity.
    """
    if not new_pairs:
        return []

    existing_texts = [p["natural"] for p in existing_pairs]
    new_texts      = [p["natural"] for p in new_pairs]

    existing_embs = _embed(existing_texts) if existing_texts else []
    new_embs      = _embed(new_texts)

    kept      = []
    pool_embs = list(existing_embs)   # grows as we accept new pairs

    for i, pair in enumerate(new_pairs):
        emb    = new_embs[i]
        is_dup = any(_cosine(emb, e) >= threshold for e in pool_embs)

        if is_dup:
            print(f"   🔁 Dedup skip: \"{pair['natural'][:60]}\"")
        else:
            kept.append(pair)
            pool_embs.append(emb)

    return kept


# ── SQL validation ────────────────────────────────────────────────────────────

def _validate(pairs: list[dict]) -> tuple[list[dict], list[dict]]:
    """Execute each SQL against the DB. Returns (valid, failed)."""
    valid, failed = [], []
    for pair in pairs:
        sql = pair.get("sql", "").strip()
        if not sql:
            failed.append(pair)
            continue
        try:
            run_query(sql)
            valid.append(pair)
        except Exception as e:
            print(f"   ❌ \"{pair['natural'][:50]}\" → {str(e)[:80]}")
            failed.append(pair)
    return valid, failed


# ── LLM pair extraction ───────────────────────────────────────────────────────

def _clean_generated_sql(sql: str) -> str:
    """
    Clean SQL extracted from LLM output.
    Strips trailing semicolons, junk appended after the query
    (e.g. '====== TABLE : tblXxx' separators from multi-table prompts),
    and markdown fences.
    """
    sql = sql.strip()
    # Strip markdown
    sql = re.sub(r"```sql\s*", "", sql, flags=re.IGNORECASE)
    sql = re.sub(r"```\s*", "", sql)
    # Take only up to first semicolon (junk often starts after it)
    if ";" in sql:
        sql = sql.split(";")[0].strip()
    # Strip trailing junk lines (separators, table headers, etc.)
    lines = []
    for line in sql.split("\n"):
        if re.match(r"^={3,}", line.strip()):
            break
        if re.match(r"^TABLE\s*:", line.strip(), re.IGNORECASE):
            break
        if re.match(r"^Question:", line.strip(), re.IGNORECASE):
            break
        lines.append(line)
    sql = "\n".join(lines).strip()
    return sql if sql.upper().startswith(("SELECT", "WITH")) else ""


def _extract_pairs(raw: str, tag: str) -> list[dict]:
    """
    Parse LLM output into structured (natural, sql) pairs.
    Primary format:  Q: <question> | SQL: <query>
    Fallback format: numbered list with Q: and SQL: on separate lines.
    """
    pairs = []

    # Primary pattern
    for natural, sql in re.findall(
        r"Q:\s*(.+?)\s*\|\s*SQL:\s*(.+?)(?=Q:|$)",
        raw, re.DOTALL | re.IGNORECASE
    ):
        natural = natural.strip().strip('"').strip("'")
        sql     = _clean_generated_sql(sql)
        if natural and sql:
            pairs.append({"natural": natural, "sql": sql, "note": f"Auto-generated ({tag})"})

    if pairs:
        return pairs

    # Fallback: numbered lines
    current_q = None
    for line in raw.split("\n"):
        line  = line.strip()
        qm    = re.match(r"^\d+[\.\)]\s*Q:\s*(.+)", line, re.IGNORECASE)
        sm    = re.match(r"^\s*SQL:\s*(.+)", line, re.IGNORECASE)
        if qm:
            current_q = qm.group(1).strip().strip('"')
        elif sm and current_q:
            sql = _clean_generated_sql(sm.group(1))
            if sql:
                pairs.append({"natural": current_q, "sql": sql, "note": f"Auto-generated ({tag})"})
            current_q = None

    return pairs


# ── SOURCE: Schema ────────────────────────────────────────────────────────────

def _gen_schema(schema: dict, enrichment: dict) -> list[dict]:
    """Generate per-table pairs from schema + enrichment."""
    print("\n📋 SOURCE: Schema")
    all_pairs = []

    for table_name, info in schema["tables"].items():
        cols     = ", ".join(f"{c['name']} ({c['type']})" for c in info["columns"])
        desc     = enrichment.get(table_name, "")[:400]
        fks      = info.get("foreign_keys", [])
        fk_text  = ""
        if fks:
            fk_text = "Foreign keys: " + ", ".join(
                f"{fk['column']} → {fk['references_table']}.{fk['references_column']}"
                for fk in fks
            )

        prompt = f"""You are a WMS SQL expert generating training data.

Table: {table_name}
Columns: {cols}
{fk_text}
Description: {desc}

Generate exactly {PAIRS_PER_TABLE} realistic business questions a warehouse manager would ask about this table, with correct Microsoft SQL Server queries.

Rules:
- Questions must be specific and operational (not generic "show all records")
- Include: COUNT, date filters (today / last 7/30 days), status filters, TOP N, GROUP BY
- Use ONLY the exact columns listed above
- MSSQL syntax: TOP N, GETDATE(), DATEADD(), CAST(col AS DATE)
- "today" = CAST(col AS DATE) = CAST(GETDATE() AS DATE)
- "last 30 days" = col >= DATEADD(DAY, -30, GETDATE())
- String values in quotes, numeric values unquoted

Format every pair EXACTLY as one line:
Q: <question> | SQL: <mssql query>

Generate {PAIRS_PER_TABLE} pairs:"""

        print(f"   🔧 {table_name}...")
        try:
            raw   = generate(prompt, model=GENERATOR_MODEL)
            pairs = _extract_pairs(raw, f"schema:{table_name}")
            print(f"      → {len(pairs)} extracted")
            all_pairs.extend(pairs)
        except Exception as e:
            print(f"   ⚠️  {table_name}: {e}")
        time.sleep(0.5)

    return all_pairs


# ── SOURCE: Glossary ──────────────────────────────────────────────────────────

def _gen_glossary(glossary: dict, schema: dict) -> list[dict]:
    """Generate pairs from every glossary term."""
    print("\n📖 SOURCE: Glossary")
    all_pairs = []

    for term, definition in glossary.items():
        if term.startswith("_"):
            continue

        formula     = definition.get("formula", "")
        description = definition.get("description", "")
        tables      = definition.get("tables", [])
        aliases     = definition.get("aliases", [])

        cols_text = ""
        for t in tables:
            if t in schema["tables"]:
                cols = ", ".join(c["name"] for c in schema["tables"][t]["columns"][:15])
                cols_text += f"\n  {t}: {cols}"

        prompt = f"""You are a WMS SQL expert generating training data.

Business term: {term}
Formula: {formula}
Description: {description}
Also known as: {', '.join(aliases)}
Relevant tables:{cols_text}

Generate {PAIRS_PER_TERM} question variations a warehouse manager would ask about "{term}", with correct MSSQL queries using the formula above.

Include time variations: today, this week, last 30 days, this month.
Include aggregate variations: count, list, compare by warehouse.

Format every pair EXACTLY as one line:
Q: <question> | SQL: <mssql query>

Generate {PAIRS_PER_TERM} pairs:"""

        print(f"   🔧 {term}...")
        try:
            raw   = generate(prompt, model=GENERATOR_MODEL)
            pairs = _extract_pairs(raw, f"glossary:{term}")
            print(f"      → {len(pairs)} extracted")
            all_pairs.extend(pairs)
        except Exception as e:
            print(f"   ⚠️  {term}: {e}")
        time.sleep(0.5)

    return all_pairs


# ── SOURCE: FK Graph ──────────────────────────────────────────────────────────

def _gen_graph(schema: dict, enrichment: dict) -> list[dict]:
    """Generate multi-join pairs from FK relationships."""
    print("\n🕸️  SOURCE: FK Graph")
    all_pairs = []
    graph     = build_graph(schema)

    seen = set()
    connected = []
    for table_a, info in schema["tables"].items():
        for fk in info.get("foreign_keys", []):
            table_b = fk["references_table"]
            if table_b not in schema["tables"]:
                continue
            key = tuple(sorted([table_a, table_b]))
            if key not in seen:
                seen.add(key)
                connected.append((table_a, table_b, fk))

    print(f"   Found {len(connected)} FK-connected table pairs")

    for table_a, table_b, fk in connected:
        cols_a     = ", ".join(c["name"] for c in schema["tables"][table_a]["columns"][:12])
        cols_b     = ", ".join(c["name"] for c in schema["tables"][table_b]["columns"][:12])
        desc_a     = enrichment.get(table_a, "")[:150]
        desc_b     = enrichment.get(table_b, "")[:150]
        join_cond  = f"{table_a}.{fk['column']} = {table_b}.{fk['references_column']}"
        edges      = find_join_paths_for_tables(graph, [table_a, table_b])
        join_paths = format_joins_for_prompt(edges)

        prompt = f"""You are a WMS SQL expert generating training data.

Table A: {table_a}
Columns: {cols_a}
Description: {desc_a}

Table B: {table_b}
Columns: {cols_b}
Description: {desc_b}

JOIN: {join_cond}
Verified join path: {join_paths}

Generate {PAIRS_PER_JOIN} questions requiring a JOIN between these tables, with correct MSSQL queries.

MUST include at least one "zero-activity" or "no matching records" pattern:
  → Use LEFT JOIN with the date/status filter in the ON clause (NOT WHERE)
  → Then WHERE right_table.key IS NULL to find rows with zero matches
  → This is the correct way — putting the filter in WHERE converts LEFT JOIN to INNER JOIN

Format every pair EXACTLY as one line:
Q: <question> | SQL: <mssql query>

Generate {PAIRS_PER_JOIN} pairs:"""

        print(f"   🔧 {table_a} ↔ {table_b}...")
        try:
            raw   = generate(prompt, model=GENERATOR_MODEL)
            pairs = _extract_pairs(raw, f"graph:{table_a}+{table_b}")
            print(f"      → {len(pairs)} extracted")
            all_pairs.extend(pairs)
        except Exception as e:
            print(f"   ⚠️  {table_a}↔{table_b}: {e}")
        time.sleep(0.5)

    return all_pairs


# ── SOURCE: Web ───────────────────────────────────────────────────────────────

def _web_search(query: str, max_results: int = 3) -> str:
    """DuckDuckGo HTML search — no API key needed."""
    try:
        encoded = urllib.parse.quote_plus(query)
        url     = f"https://html.duckduckgo.com/html/?q={encoded}"
        req     = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; nlq-training/1.0)"}
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="ignore")

        snippets = re.findall(
            r'class="result__snippet"[^>]*>(.*?)</a>', html, re.DOTALL
        )
        clean = []
        for s in snippets[:max_results]:
            text = re.sub(r"<[^>]+>", "", s).strip()
            if text:
                clean.append(text)
        return "\n".join(clean)

    except Exception as e:
        print(f"   ⚠️  Web search failed '{query}': {e}")
        return ""


def _gen_web(schema: dict, enrichment: dict, glossary: dict) -> list[dict]:
    """Fetch WMS industry terminology via web, map to schema, generate pairs."""
    print("\n🌐 SOURCE: Web")
    all_pairs = []

    table_names       = list(schema["tables"].keys())
    enrichment_summary = "\n".join(
        f"- {k}: {v[:100]}" for k, v in list(enrichment.items())[:12]
    )
    covered_terms = list(glossary.keys())

    for search_term in WMS_SEARCH_TERMS:
        print(f"   🔍 {search_term}")
        web_ctx = _web_search(search_term)

        if not web_ctx:
            print(f"      → no results")
            continue

        prompt = f"""You are a WMS SQL expert generating training data.

Available tables: {', '.join(table_names[:15])}

Table descriptions:
{enrichment_summary}

Web research on "{search_term}":
{web_ctx[:600]}

Already covered terms (skip these): {', '.join(covered_terms)}

Based on this WMS industry knowledge, generate {PAIRS_PER_WEB} realistic questions a warehouse manager would ask that are NOT covered by the existing terms. Map them to the available tables using correct MSSQL queries.

Only generate pairs for concepts that can be answered using the available tables listed above.

Format every pair EXACTLY as one line:
Q: <question> | SQL: <mssql query>

Generate {PAIRS_PER_WEB} pairs:"""

        try:
            raw   = generate(prompt, model=GENERATOR_MODEL)
            pairs = _extract_pairs(raw, f"web:{search_term[:30]}")
            print(f"      → {len(pairs)} extracted")
            all_pairs.extend(pairs)
        except Exception as e:
            print(f"   ⚠️  Generation failed: {e}")
        time.sleep(1.0)

    return all_pairs


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run(
    sources:          list[str],
    dry_run:          bool  = False,
    dedup_threshold:  float = DEDUP_THRESHOLD,
) -> dict:
    """
    Full generation pipeline: generate → validate → dedup → save.

    Args:
        sources:         list of source names to run
        dry_run:         validate but do not write to file
        dedup_threshold: cosine similarity threshold for dedup

    Returns:
        stats dict
    """
    if not is_ollama_running():
        print("❌ Ollama is not running. Start it and retry.")
        sys.exit(1)

    # Verify nomic-embed-text is available
    try:
        _embed(["test"])
        print(f"✅ {EMBEDDING_MODEL} ready")
    except Exception as e:
        print(f"❌ {EMBEDDING_MODEL} not available: {e}")
        print(f"   Run: ollama pull {EMBEDDING_MODEL}")
        sys.exit(1)

    # Load existing state
    existing_pairs: list[dict] = []
    if TRAINING_PAIRS_PATH.exists():
        existing_pairs = json.loads(TRAINING_PAIRS_PATH.read_text(encoding="utf-8"))
        print(f"📂 Existing pairs: {len(existing_pairs)}")

    enrichment: dict = {}
    if ENRICHMENT_PATH.exists():
        enrichment = json.loads(ENRICHMENT_PATH.read_text(encoding="utf-8"))
        print(f"📋 Enrichment: {len(enrichment)} tables")

    schema   = crawl_schema()
    glossary = load_glossary()

    print(f"🗄️  Schema: {len(schema['tables'])} tables")
    print(f"📖 Glossary: {len(glossary)} terms")
    print(f"🎯 Sources: {', '.join(sources)}")
    print(f"🔁 Dedup threshold: {dedup_threshold}")
    print()

    # Generate
    generated: list[dict] = []
    if "schema"   in sources: generated.extend(_gen_schema(schema, enrichment))
    if "glossary" in sources: generated.extend(_gen_glossary(glossary, schema))
    if "graph"    in sources: generated.extend(_gen_graph(schema, enrichment))
    if "web"      in sources: generated.extend(_gen_web(schema, enrichment, glossary))

    print(f"\n{'='*60}")
    print(f"📊 Generated: {len(generated)} raw pairs")

    if not generated:
        print("⚠️  Nothing generated.")
        return {"generated": 0, "validated": 0, "deduped_kept": 0, "saved": 0}

    # Validate
    print(f"\n🔍 Validating {len(generated)} pairs against the database...")
    valid, failed = _validate(generated)
    print(f"   ✅ Valid: {len(valid)}  ❌ Failed: {len(failed)}")

    # Dedup
    print(f"\n🔁 Deduplicating (threshold={dedup_threshold})...")
    unique = _dedup(valid, existing_pairs, threshold=dedup_threshold)
    print(f"   Kept {len(unique)} unique (dropped {len(valid) - len(unique)} duplicates)")

    # Save
    if not dry_run and unique:
        merged = existing_pairs + unique
        TRAINING_PAIRS_PATH.write_text(
            json.dumps(merged, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\n💾 Saved {len(unique)} new pairs → {TRAINING_PAIRS_PATH.name} ({len(merged)} total)")
    elif dry_run:
        print(f"\n🧪 Dry run — {len(unique)} pairs would be saved (not written)")
    else:
        print(f"\n⚠️  No new unique pairs to save")

    print(f"{'='*60}\n")

    return {
        "generated":    len(generated),
        "validated":    len(valid),
        "failed":       len(failed),
        "deduped_kept": len(unique),
        "total_after":  len(existing_pairs) + (0 if dry_run else len(unique)),
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Auto-generate training pairs for the NLQ engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--source", action="append", dest="sources",
        choices=["schema", "glossary", "graph", "web"],
        help="Knowledge source (can repeat: --source schema --source web)",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Run all sources: schema + glossary + graph + web",
    )
    parser.add_argument(
        "--db-url",
        help='DB connection string e.g. "mssql+pyodbc://user:pass@server/db?driver=ODBC+Driver+17+for+SQL+Server"',
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Generate and validate but do NOT write to training_pairs.json",
    )
    parser.add_argument(
        "--dedup-threshold", type=float, default=DEDUP_THRESHOLD,
        help=f"Cosine similarity threshold for dedup (default: {DEDUP_THRESHOLD})",
    )

    args = parser.parse_args()

    if args.db_url:
        set_db_url(args.db_url)
        print(f"🔌 DB: {args.db_url[:60]}...")
    else:
        print("⚠️  No --db-url — using default SQLite sample DB.")
        print("   SQL validation may fail on WMS-specific tables.\n")

    sources = args.sources or []
    if args.all:
        sources = ["schema", "glossary", "graph", "web"]
    if not sources:
        parser.print_help()
        print("\n❌ Specify at least one --source or use --all")
        sys.exit(1)

    stats = run(
        sources=sources,
        dry_run=args.dry_run,
        dedup_threshold=args.dedup_threshold,
    )

    print("📈 Stats:")
    for k, v in stats.items():
        print(f"   {k}: {v}")

    if stats.get("deduped_kept", 0) > 0 and not args.dry_run:
        print(f"\n✅ Done. Re-index with: python training_runner.py --db-url=...")
    elif stats.get("deduped_kept", 0) == 0:
        print(f"\n💡 All generated pairs were duplicates — nothing new to add.")
