"""
disambiguator.py — Catches ambiguous, meta, and context-gapped questions
BEFORE they enter the SQL generation pipeline.

Three detection layers, cheapest first:

  Layer 1: META DETECTION (rule-based, zero cost)
    "list tables", "what columns does X have"
    → answered directly from schema dict, no SQL needed

  Layer 2: CONTEXT GAP (rule-based, zero cost)
    Short question with referential words but no history
    → ask user to rephrase

  Layer 3: VAGUENESS CHECK (rule-based first, LLM only as last resort)
    Check glossary, anchors, domain keywords BEFORE calling any LLM.
    If ANY domain signal exists → proceed. LLM only fires for questions
    with zero domain signal AND under 5 words. Practically never fires.
"""

import re
import json
from pathlib import Path
from backend.llm.ollama_client import generate


# ── LAYER 1: META-QUESTION DETECTION ─────────────────────────────────────────

_META_PATTERNS = [
    (r"\b(?:list|show|what|which|how many|give|get|display)\b.*\b(?:tables?|entities?|collections?)\b", "list_tables"),
    (r"\btable\s+list\b", "list_tables"),
    (r"\b(?:all|available|existing)\s+tables?\b", "list_tables"),
    (r"\bwhat.*(?:schema|database|db)\b.*(?:look|have|contain)", "list_tables"),
    (r"\bshow.*(?:schema|database|db)\b", "list_tables"),
    (r"\b(?:columns?|fields?)\b.*\b(?:in|of|for|from)\s+(\w+)", "list_columns"),
    (r"\b(?:what|which|show|list|describe)\b.*\b(?:columns?|fields?)\b", "list_columns"),
    (r"\bdescribe\s+(\w+)\b", "list_columns"),
    (r"\b(?:what|which)\s+(?:database|db|server)\b", "db_info"),
    (r"\bconnected\s+(?:to|database|db)\b", "db_info"),
]


def _check_meta(question: str, schema: dict) -> dict | None:
    """Layer 1: Detect meta-questions about the database structure."""
    q_lower = question.lower().strip()

    for pattern, action in _META_PATTERNS:
        match = re.search(pattern, q_lower)
        if not match:
            continue

        if action == "list_tables":
            tables = sorted(schema.get("tables", {}).keys())
            if not tables:
                return {"action": "meta", "answer": "No tables found. Run /connect first.", "data": []}
            answer = f"The database has {len(tables)} table{'s' if len(tables) != 1 else ''}:\n"
            for t in tables:
                col_count = len(schema["tables"][t].get("columns", []))
                answer += f"  • {t} ({col_count} columns)\n"
            return {
                "action": "meta",
                "answer": answer.strip(),
                "data": [{"table_name": t, "columns": len(schema["tables"][t].get("columns", []))} for t in tables],
            }

        elif action == "list_columns":
            table_name = _extract_table_name(q_lower, schema)
            if table_name:
                cols = schema["tables"][table_name].get("columns", [])
                answer = f"{table_name} has {len(cols)} columns:\n"
                for c in cols[:30]:
                    answer += f"  • {c['name']} ({c.get('type', '?')})\n"
                if len(cols) > 30:
                    answer += f"  ... and {len(cols) - 30} more"
                return {
                    "action": "meta",
                    "answer": answer.strip(),
                    "data": [{"column": c["name"], "type": c.get("type", "?")} for c in cols],
                }
            else:
                tables = sorted(schema.get("tables", {}).keys())
                return {
                    "action": "clarify",
                    "reason": "column_no_table",
                    "suggestions": [f"Show columns in {t}" for t in tables[:5]]
                    + (["(more tables available — specify by name)"] if len(tables) > 5 else []),
                }

        elif action == "db_info":
            return {"action": "meta", "answer": f"Connected database has {len(schema.get('tables', {}))} indexed tables.", "data": []}

    return None


def _extract_table_name(question_lower: str, schema: dict) -> str | None:
    """Find a table name in the question — exact match or stripped tbl prefix."""
    tables = schema.get("tables", {})
    for table_name in tables:
        if table_name.lower() in question_lower:
            return table_name
    for table_name in tables:
        short = table_name.lower().replace("tbl", "")
        if re.search(rf'\b{re.escape(short)}\b', question_lower):
            return table_name
    return None


# ── LAYER 2: CONTEXT GAP DETECTION ───────────────────────────────────────────

_REFERENTIAL_WORDS = {
    "them", "those", "that", "these", "it", "they", "its",
    "such", "above", "previous", "earlier", "last",
}

_DOMAIN_KEYWORDS = {
    "item", "items", "bin", "bins", "user", "users", "order", "orders",
    "inventory", "stock", "inbound", "outbound", "putaway", "pickup",
    "receipt", "delivery", "picker", "warehouse", "storage", "quality",
    "goods", "shipment", "staging", "grn", "asn", "sku", "barcode",
    "preinbound", "preoutbound", "container", "pallet", "dispatch",
    "shipped", "received", "picked", "sold", "sales", "transfer",
    "aisle", "rack", "location", "operator", "report", "status",
    "created", "confirmed", "cancelled", "pending", "completed",
    "today", "yesterday", "week", "month", "year", "date",
}


def _check_context_gap(question: str, has_history: bool) -> dict | None:
    """Layer 2: Follow-up-shaped question with no history → ask to rephrase."""
    if has_history:
        return None

    q_lower = question.lower().strip()
    words = q_lower.split()
    cleaned = {w.strip("?.,!;:'\"()") for w in words}

    has_referential = bool(cleaned & _REFERENTIAL_WORDS)
    has_domain = bool(cleaned & _DOMAIN_KEYWORDS)

    if has_referential and not has_domain and len(words) <= 10:
        return {
            "action": "clarify",
            "reason": "context_gap",
            "suggestions": [
                "Could you rephrase with more detail? For example:",
                "\"Show items with zero outbound activity\"",
                "\"List all storage bins in aisle A\"",
                "\"Which users picked the most items this week?\"",
            ],
        }
    return None


# ── LAYER 3: VAGUENESS CHECK ─────────────────────────────────────────────────
# Rule-based first. LLM only fires for truly keyword-free short questions.

# Load glossary aliases at module level for fast lookup
_GLOSSARY_TERMS: set[str] = set()


def _load_glossary_terms():
    """Load all glossary aliases into a flat set for fast matching."""
    global _GLOSSARY_TERMS
    try:
        path = Path(__file__).parent.parent / "core" / "glossary.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        terms = set()
        for key, entry in data.items():
            if key.startswith("_"):
                continue
            # Add the key itself (underscores to spaces)
            terms.add(key.replace("_", " "))
            # Add all aliases
            for alias in entry.get("aliases", []):
                terms.add(alias.lower())
        _GLOSSARY_TERMS = terms
    except Exception as e:
        print(f"   ⚠️  Could not load glossary for disambiguation: {e}")
        _GLOSSARY_TERMS = set()


# Load on import
_load_glossary_terms()


def _has_glossary_match(question: str) -> bool:
    """Does the question match any glossary term or alias?"""
    q_lower = question.lower().strip()
    for term in _GLOSSARY_TERMS:
        if term in q_lower:
            return True
    return False


def _has_domain_signal(question: str) -> bool:
    """Does the question contain any WMS domain keyword?"""
    words = set(question.lower().split())
    cleaned = {w.strip("?.,!;:'\"()") for w in words}
    return bool(cleaned & _DOMAIN_KEYWORDS)


DISAMBIGUATION_MODEL = "llama3.2:3b"

_VAGUE_PROMPT = """You are a query classifier for a warehouse database.
The database has: inventory, items, bins, inbound/outbound orders, goods receipts, putaway, pickup, quality, users, staging.

Is this question clear enough to generate SQL, or too vague?

USER QUESTION: "{question}"

Respond ONLY:
CLEAR
or
AMBIGUOUS
- interpretation 1
- interpretation 2"""


def _check_vagueness_llm(question: str) -> dict | None:
    """LLM vagueness check — last resort, almost never fires."""
    try:
        response = generate(
            _VAGUE_PROMPT.format(question=question),
            model=DISAMBIGUATION_MODEL
        ).strip()
    except Exception as e:
        print(f"   ⚠️  Disambiguation LLM failed ({e}), proceeding")
        return None

    if response.upper().startswith("CLEAR"):
        return None

    if "AMBIGUOUS" in response.upper():
        suggestions = []
        for line in response.split("\n"):
            line = line.strip()
            if line.startswith(("- ", "• ")):
                s = line.lstrip("-•").strip()
                if s:
                    suggestions.append(s)
        if suggestions:
            return {"action": "clarify", "reason": "vague_question", "suggestions": suggestions[:3]}

    return None


# ── PUBLIC API ───────────────────────────────────────────────────────────────

def detect_disambiguation(question: str, schema: dict, has_history: bool) -> dict:
    """
    Run all disambiguation layers. Called from query_head.ask().

    Returns:
        {"action": "proceed"}                              → continue pipeline
        {"action": "meta", "answer": ..., "data": [...]}   → return directly
        {"action": "clarify", "reason": ..., "suggestions": [...]} → show options
    """
    # Layer 1: Meta-question (rule-based)
    meta = _check_meta(question, schema)
    if meta:
        print(f"   🏷️  Disambiguation: meta-question")
        return meta

    # Layer 2: Context gap (rule-based)
    gap = _check_context_gap(question, has_history)
    if gap:
        print(f"   🔍 Disambiguation: context gap")
        return gap

    # Layer 3: Vagueness — rule checks first, LLM only as last resort
    # If ANY domain signal exists, proceed without LLM
    if _has_domain_signal(question):
        return {"action": "proceed"}

    if _has_glossary_match(question):
        return {"action": "proceed"}

    # No domain signal at all — only call LLM for very short questions
    words = question.lower().split()
    if len(words) <= 5:
        print(f"   🌫️  Disambiguation: no domain signal, short query — checking LLM")
        vague = _check_vagueness_llm(question)
        if vague:
            return vague

    return {"action": "proceed"}


# ── TESTS ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_schema = {
        "tables": {
            "tblinventory": {"columns": [{"name": "itm_code", "type": "VARCHAR"}]},
            "tblstoragebin": {"columns": [{"name": "st_bin", "type": "VARCHAR"}]},
            "tblhhtuser": {"columns": [{"name": "usr_id", "type": "VARCHAR"}]},
        }
    }

    test_cases = [
        # META
        ("list tables", True, "meta"),
        ("what tables are in the database?", True, "meta"),
        ("describe tblstoragebin", True, "meta"),

        # CONTEXT GAP
        ("sort them by date", False, "clarify"),
        ("filter those results", False, "clarify"),

        # NOT a gap when history exists
        ("sort them by date", True, "proceed"),

        # CLEAR — domain keywords present
        ("which items have never been picked", True, "proceed"),
        ("show putaway records for today", True, "proceed"),
        ("how many bins are empty", True, "proceed"),
        ("show items currently in quality check", True, "proceed"),
        ("top 10 selling items last 6 months", True, "proceed"),
    ]

    print("🔍 Testing disambiguator:\n")
    for question, has_history, expected in test_cases:
        result = detect_disambiguation(question, test_schema, has_history)
        actual = result["action"]
        ok = "✅" if actual == expected else "❌"
        tag = "+hist" if has_history else "-hist"
        print(f"  {ok} [{tag:5s}] {question:45s} → {actual:8s} (expected: {expected})")
