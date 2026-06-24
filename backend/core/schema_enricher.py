"""
schema_enricher.py — LLM-generated plain English descriptions for the schema.

For each table, asks the LLM: "what does this table store, and what does each column mean?"
Saves the answers to a JSON file. Later, RAG will embed these descriptions and retrieve
only the most relevant tables per question.

This is a SLOW step — one LLM call per table. Designed to run once at install time
(or whenever the schema changes), not on every user query.
"""

import json
from pathlib import Path

from backend.core.schema_crawler import crawl_schema
from backend.core.db_connector import get_table_whitelist
from backend.llm.ollama_client import generate
from backend.llm.prompt_builder import build_enrichment_prompt, strip_enrichment_preamble


ENRICHMENT_MODEL = "llama3.1:8b"
ENRICHMENT_PATH = Path(__file__).parent / "schema_enrichment.json"


def _filter_by_whitelist(enrichment: dict) -> dict:
    """If a table whitelist is active, return only those tables."""
    whitelist = get_table_whitelist()
    if not whitelist:
        return enrichment
    whitelist_lower = {t.lower() for t in whitelist}
    filtered = {k: v for k, v in enrichment.items() if k.lower() in whitelist_lower}
    print(f"📋 Whitelist filter: returning {len(filtered)} of {len(enrichment)} cached tables.")
    return filtered


def enrich_schema(force_refresh: bool = False) -> dict:
    """
    Generate plain English descriptions for every table in the schema.

    Args:
        force_refresh: if True, re-runs enrichment even if cached file exists.

    Returns:
        dict mapping table_name -> description text
    """
    if ENRICHMENT_PATH.exists() and not force_refresh:
        print(f"📂 Using cached enrichment at {ENRICHMENT_PATH}")
        with open(ENRICHMENT_PATH, "r", encoding="utf-8") as f:
            cached = json.load(f)

        # Incremental: detect tables added to DB since last enrichment run
        try:
            current_schema = crawl_schema()
            current_tables = set(current_schema["tables"].keys())
            cached_tables = set(cached.keys())

            missing = current_tables - cached_tables
            if missing:
                print(f"⚠️  {len(missing)} tables in DB not in cache. Enriching missing tables...")
                for table_name in missing:
                    info = current_schema["tables"][table_name]
                    print(f"  Describing table: {table_name}...")
                    prompt = build_enrichment_prompt(
                        table_name=table_name,
                        columns=info["columns"],
                        samples=info["samples"],
                    )
                    description = strip_enrichment_preamble(
                        generate(prompt, model=ENRICHMENT_MODEL).strip()
                    )
                    cached[table_name] = description
                    print(f"  ✅ Done.\n")

                    # Save after each table — never lose progress
                    with open(ENRICHMENT_PATH, "w", encoding="utf-8") as f:
                        json.dump(cached, f, indent=2, ensure_ascii=False)

                print(f"💾 Updated enrichment — now {len(cached)} tables.")
        except Exception as e:
            print(f"⚠️  Could not verify cache against DB: {e}")
            print("   Using cached enrichment as-is.")

        return _filter_by_whitelist(cached)

    print("🧠 Running schema enrichment (this calls the LLM once per table)...\n")
    schema = crawl_schema()
    enrichment = {}

    # Resumable: load any partial progress from a previous interrupted run
    if ENRICHMENT_PATH.exists():
        try:
            with open(ENRICHMENT_PATH, "r", encoding="utf-8") as f:
                enrichment = json.load(f)
            print(f"📂 Resuming from {len(enrichment)} previously enriched tables.\n")
        except Exception:
            enrichment = {}

    for table_name, info in schema["tables"].items():
        # Skip tables already enriched
        if table_name in enrichment:
            print(f"  ⏭️  Skipping {table_name} (already enriched)")
            continue

        print(f"  Describing table: {table_name}...")
        prompt = build_enrichment_prompt(
            table_name=table_name,
            columns=info["columns"],
            samples=info["samples"],
        )
        description = strip_enrichment_preamble(
            generate(prompt, model=ENRICHMENT_MODEL).strip()
        )
        enrichment[table_name] = description
        print(f"  ✅ Done.\n")

        # Save after EACH table so progress is never lost
        with open(ENRICHMENT_PATH, "w", encoding="utf-8") as f:
            json.dump(enrichment, f, indent=2, ensure_ascii=False)

    print(f"💾 Saved enrichment to {ENRICHMENT_PATH} ({len(enrichment)} tables)")
    return _filter_by_whitelist(enrichment)


if __name__ == "__main__":
    enrichment = enrich_schema(force_refresh=True)

    print("\n" + "=" * 60)
    print("📚 Schema Enrichment Results")
    print("=" * 60)
    for table_name, description in enrichment.items():
        print(f"\n🔹 {table_name}\n")
        print(description)
        print("\n" + "-" * 60)
