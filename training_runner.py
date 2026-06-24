"""
training_runner.py — validate and index curated training pairs at startup.

Run this once at setup (or on every server start). It:
  1. Loads training_pairs.json
  2. Checks hash cache — if training_pairs.json hasn't changed, skip validation
  3. Validates each pair's SQL against the live database (if cache miss)
  4. Saves validation cache for next time
  5. Indexes all valid pairs into a dedicated ChromaDB collection

Usage:
    python training_runner.py                   # validate + index
    python training_runner.py --validate-only   # just check, don't index
    python training_runner.py --force           # ignore cache, re-validate everything
"""

import json
import sys
import hashlib
from pathlib import Path

from backend.core.db_connector import run_query, set_db_url
from backend.knowledge.store import index_training_pairs


TRAINING_PAIRS_PATH = Path(__file__).parent / "backend" / "core" / "training_pairs.json"
VALIDATION_CACHE_PATH = Path(__file__).parent / "backend" / "core" / "training_pairs_cache.json"


def _compute_hash(pairs: list[dict]) -> str:
    """Hash the training pairs content to detect changes."""
    raw = json.dumps(pairs, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _load_cache() -> dict | None:
    """Load the validation cache if it exists."""
    if not VALIDATION_CACHE_PATH.exists():
        return None
    try:
        return json.loads(VALIDATION_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def _save_cache(file_hash: str, valid_indices: list[int], failed_indices: list[int]) -> None:
    """Save validation results keyed by file hash."""
    cache = {
        "hash": file_hash,
        "valid_indices": valid_indices,
        "failed_indices": failed_indices,
    }
    VALIDATION_CACHE_PATH.write_text(
        json.dumps(cache, indent=2),
        encoding="utf-8",
    )


def load_pairs() -> list[dict]:
    """Load training pairs from JSON file."""
    if not TRAINING_PAIRS_PATH.exists():
        print(f"⚠️  No training pairs file found at {TRAINING_PAIRS_PATH}")
        return []

    with open(TRAINING_PAIRS_PATH, "r", encoding="utf-8") as f:
        pairs = json.load(f)

    if not isinstance(pairs, list):
        print("⚠️  training_pairs.json should be a JSON array of objects.")
        return []

    print(f"📂 Loaded {len(pairs)} training pairs from {TRAINING_PAIRS_PATH.name}")
    return pairs


def validate_pairs(pairs: list[dict], trust: bool = False) -> tuple[list[dict], list[dict]]:
    """
    Validate each training pair by executing its SQL against the live DB.
    Returns (valid_pairs, failed_pairs).

    trust=True: skip DB execution entirely — mark all pairs with valid SQL as trusted.
    Use when you know the SQL is correct and don't want to wait for DB round-trips.
    """
    valid = []
    failed = []

    for i, pair in enumerate(pairs):
        natural = pair.get("natural", "")
        sql = pair.get("sql", "")

        if not natural or not sql:
            print(f"  ⚠️  Pair {i+1}: missing 'natural' or 'sql' field — skipped")
            failed.append({**pair, "_error": "missing required field"})
            continue

        if trust:
            print(f"  ✅ Pair {i+1:3d}: \"{natural[:50]}\" → trusted (no DB check)")
            valid.append(pair)
            continue

        try:
            result = run_query(sql)
            row_count = len(result) if result else 0
            print(f"  ✅ Pair {i+1:3d}: \"{natural[:50]}\" → {row_count} rows")
            valid.append(pair)
        except Exception as e:
            error_msg = str(e)
            print(f"  ❌ Pair {i+1:3d}: \"{natural[:50]}\" → {error_msg}")
            failed.append({**pair, "_error": error_msg})

    return valid, failed


def run(validate_only: bool = False, force: bool = False, trust: bool = False) -> dict:
    """
    Full training pipeline: load → validate (with cache) → index.

    Args:
        validate_only: if True, just validate without indexing.
        force: if True, ignore cache and re-validate everything.
        trust: if True, skip DB execution — treat all pairs as valid. Fast, no DB needed.

    Returns:
        dict with "total", "valid", "failed", "indexed" counts.
    """
    pairs = load_pairs()
    if not pairs:
        return {"total": 0, "valid": 0, "failed": 0, "indexed": 0}

    file_hash = _compute_hash(pairs)
    cache = _load_cache()

    # Check if we can skip validation (cache always wins unless force or trust+changed)
    if not force and not trust and cache and cache.get("hash") == file_hash:
        valid_indices = cache["valid_indices"]
        failed_indices = cache["failed_indices"]
        valid = [pairs[i] for i in valid_indices if i < len(pairs)]
        failed = [pairs[i] for i in failed_indices if i < len(pairs)]
        print(f"⚡ Cache hit — skipping validation ({len(valid)} valid, {len(failed)} failed)")
    else:
        if force:
            print(f"🔄 Force mode — re-validating all {len(pairs)} pairs")
        elif cache:
            print(f"📝 training_pairs.json changed — re-validating")
        else:
            print(f"🆕 No validation cache — validating {len(pairs)} pairs")

        if trust:
            print(f"\n⚡ Trust mode — skipping DB validation, indexing all {len(pairs)} pairs...\n")
        else:
            print(f"\n🔍 Validating {len(pairs)} training pairs against the database...\n")
        valid, failed = validate_pairs(pairs, trust=trust)

        # Save cache
        valid_set = set(id(p) for p in valid)
        valid_indices = [i for i, p in enumerate(pairs) if id(p) in valid_set]
        failed_indices = [i for i in range(len(pairs)) if i not in set(valid_indices)]
        _save_cache(file_hash, valid_indices, failed_indices)
        print(f"💾 Validation cache saved")

    print(f"\n{'='*50}")
    print(f"📊 Validation: {len(valid)} passed, {len(failed)} failed out of {len(pairs)}")

    if failed:
        print(f"\n⚠️  {len(failed)} failed pairs — fix SQL in training_pairs.json and re-run with --force")

    indexed = 0
    if not validate_only and valid:
        print(f"\n📥 Indexing {len(valid)} validated pairs into ChromaDB...")
        index_training_pairs(valid)
        indexed = len(valid)
    elif validate_only:
        print(f"\n   (--validate-only mode, skipping ChromaDB indexing)")

    print(f"{'='*50}\n")

    return {
        "total": len(pairs),
        "valid": len(valid),
        "failed": len(failed),
        "indexed": indexed,
    }


if __name__ == "__main__":
    validate_only = "--validate-only" in sys.argv
    force = "--force" in sys.argv
    trust = "--trust" in sys.argv

    db_url_arg = next((a for a in sys.argv if a.startswith("--db-url=")), None)
    if db_url_arg:
        db_url = db_url_arg.split("=", 1)[1]
        set_db_url(db_url)
        print(f"🔌 Using DB: {db_url[:60]}...")
    else:
        print("⚠️  No --db-url provided — using default SQLite sample DB.")
        print('   python training_runner.py --db-url="mssql+pyodbc://..." [--validate-only] [--force]')
        print()

    result = run(validate_only=validate_only, force=force, trust=trust)

    if result["failed"] > 0:
        print(f"💡 {result['failed']} pairs need fixing. Edit training_pairs.json and retry with --force.")
    elif result["valid"] > 0:
        print(f"🎉 All {result['valid']} pairs valid and indexed.")
