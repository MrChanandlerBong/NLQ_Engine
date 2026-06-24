"""
glossary_loader.py — business definitions / custom metrics layer.

What it does:
  Companies define their own computed metrics in glossary.json. Examples:
    - "putaway_throughput" = putaway_qty / total_time
    - "customer_lifetime_value" = total_revenue / months_active

  At query time, we check if the user's question mentions any known metric.
  If yes, we inject the formula into the SQL gen prompt so the model knows
  exactly how to compute it instead of guessing.

Why:
  Every company has terms only THEIR team uses. "Throughput" means different
  things at different companies. The model can't guess — but it can read
  a glossary if we give it one.

Design decisions:
  - Glossary is READ-ONLY. The system never modifies it.
  - Matching is substring-based (case-insensitive) — fast, deterministic.
  - Underscores in metric names auto-match against spaces in user questions
    ("putaway_throughput" matches "putaway throughput").
  - Admin can add aliases for natural-language variants ("AOV", "throughput").
  - Unit conversions happen in the GENERATED SQL, never in the source DB.
"""

import json
from pathlib import Path


GLOSSARY_PATH = Path(__file__).parent / "glossary.json"


def load_glossary() -> dict:
    """Load the glossary JSON file. Returns empty dict if it doesn't exist."""
    if not GLOSSARY_PATH.exists():
        return {}
    try:
        with open(GLOSSARY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"⚠️  Could not load glossary: {e}")
        return {}


def _norm(text: str) -> str:
    """Normalize text for matching: lowercase, underscores → spaces, collapse whitespace."""
    return " ".join(text.lower().replace("_", " ").split())


def match_glossary(question: str, glossary: dict = None) -> list[dict]:
    """
    Find which glossary entries are mentioned in the question.

    Match strategy: substring matching on the normalized metric name
    plus all aliases. Returns the matched entries in the order they
    appear in the question.

    Args:
        question: the user's natural language question
        glossary: dict from load_glossary() — loads it if not provided

    Returns:
        List of matched entries with name + formula + description + unit:
        [
            {"name": "putaway_throughput", "formula": "...", "description": "...", "unit": "..."},
            ...
        ]
        Empty list if no matches.
    """
    if glossary is None:
        glossary = load_glossary()
    if not glossary:
        return []

    q_norm = _norm(question)
    matches = []

    for metric_name, entry in glossary.items():
        # Skip private fields
        if metric_name.startswith("_"):
            continue

        # Collect all the strings to try matching
        candidates = [_norm(metric_name)]
        for alias in entry.get("aliases", []):
            candidates.append(_norm(alias))

        # Find the earliest match position (so we return matches in question order)
        earliest = None
        for cand in candidates:
            if not cand:
                continue
            pos = q_norm.find(cand)
            if pos >= 0 and (earliest is None or pos < earliest):
                earliest = pos

        if earliest is not None:
            matches.append({
                "position": earliest,
                "name": metric_name,
                "formula": entry.get("formula", ""),
                "description": entry.get("description", ""),
                "unit": entry.get("unit", ""),
                "tables": entry.get("tables", []),
            })

    # Sort by position so matches appear in the order they were mentioned
    matches.sort(key=lambda m: m["position"])
    # Remove the position key from output
    for m in matches:
        del m["position"]
    return matches


def format_glossary_for_prompt(matches: list[dict]) -> str:
    """
    Format matched glossary entries for injection into the SQL gen prompt.

    Returns a human-readable block the LLM can use directly.
    Empty string if no matches.
    """
    if not matches:
        return ""

    lines = []
    for m in matches:
        line = f"- {m['name']}: {m['description']}"
        if m["formula"]:
            line += f"\n    Formula: {m['formula']}"
        if m["unit"]:
            line += f"\n    Base unit: {m['unit']} (apply unit conversion in SQL if the user asks for a different unit)"
        lines.append(line)

    return "\n".join(lines)


if __name__ == "__main__":
    print(f"📂 Loading glossary from {GLOSSARY_PATH}")
    glossary = load_glossary()
    print(f"   Loaded {len(glossary)} entries: {[k for k in glossary if not k.startswith('_')]}")
    print()

    test_questions = [
        "What is the total revenue this month?",
        "Show me revenue and average order value",
        "What's the putaway throughput?",
        "Give me throughput per hour for last week",
        "What is the AOV broken down by region?",
        "How many customers are there?",   # no glossary match
    ]

    for q in test_questions:
        matches = match_glossary(q, glossary)
        print(f"❓ {q}")
        if matches:
            for m in matches:
                print(f"   ✓ Matched: {m['name']} = {m['formula']}")
            print(f"\n   Prompt injection:\n{format_glossary_for_prompt(matches)}")
        else:
            print(f"   (no glossary matches)")
        print()
