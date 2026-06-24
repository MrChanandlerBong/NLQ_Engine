"""
sql_guard.py — security checker for generated SQL queries.

Pure regex, no LLM. Fast, deterministic, can't be tricked by clever phrasing.
Returns a tuple: (is_safe: bool, reason: str | None)

Defense in depth — even if this is bypassed, the DB connection user should
be READ-ONLY at the database level. This is the second line of defense.
"""

import re       


# Operations we never want to see in user-generated SQL
DANGEROUS_KEYWORDS = [
    r"\bDROP\b",
    r"\bDELETE\b",
    r"\bUPDATE\b",
    r"\bINSERT\b",
    r"\bTRUNCATE\b",
    r"\bALTER\b",
    r"\bCREATE\b",
    r"\bREPLACE\b",
    r"\bGRANT\b",
    r"\bREVOKE\b",
    r"\bEXEC\b",
    r"\bEXECUTE\b",
    r"\bCALL\b",
    r"\bMERGE\b",
    r"\bATTACH\b",   # SQLite: attaches external DB
    r"\bDETACH\b",
    r"\bPRAGMA\b",   # SQLite: can change DB behavior
]

# Classic injection patterns
INJECTION_PATTERNS = [
    (r"--", "SQL comments are not allowed (-- can hide malicious code)"),
    (r"/\*", "Block comments are not allowed (/* ... */)"),
    (r"\*/", "Block comments are not allowed (/* ... */)"),
    (r";.*\S", "Multiple SQL statements separated by ; are not allowed"),
    (r"\bUNION\b", "UNION queries are not allowed (common injection vector)"),
    (r"\bINTO\s+OUTFILE\b", "Writing to files is not allowed"),
    (r"\bLOAD_FILE\b", "Reading server files is not allowed"),
]

# System tables we don't want users querying
SYSTEM_TABLES = [
    r"\bsqlite_master\b",
    r"\bsqlite_sequence\b",
    r"\binformation_schema\b",
    r"\bpg_catalog\b",
    r"\bpg_user\b",
    r"\bmysql\.user\b",
    r"\bsys\.\w+",  # MSSQL system tables
]


def check_sql(sql: str) -> tuple[bool, str | None]:
    """
    Check if a SQL query is safe to execute.

    Returns:
        (True, None) if safe
        (False, "reason") if blocked
    """
    if not sql or not sql.strip():
        return False, "Empty query"

    # Normalize for checking: uppercase, single spaces
    sql_upper = sql.upper()

    # 1. Must start with SELECT (after stripping whitespace and parens)
    stripped = sql.strip().lstrip("(").strip()
    if not stripped.upper().startswith(("SELECT", "WITH")):
        return False, "Only SELECT queries are allowed"

    # 2. Block dangerous keywords
    for pattern in DANGEROUS_KEYWORDS:
        if re.search(pattern, sql_upper):
            # Strip the regex \b markers from the pattern for a clean error message
            clean_keyword = pattern.replace(r"\b", "")
            return False, f"Write operations are not allowed (matched: {clean_keyword})"

    # 3. Block injection patterns
    for pattern, reason in INJECTION_PATTERNS:
        if re.search(pattern, sql, re.IGNORECASE):
            return False, reason

    # 4. Block system tables
    for pattern in SYSTEM_TABLES:
        if re.search(pattern, sql, re.IGNORECASE):
            return False, "Access to system/metadata tables is not allowed"

    return True, None


if __name__ == "__main__":
    # Test cases — safe and unsafe queries
    test_queries = [
        ("SELECT * FROM customers", True),
        ("SELECT name FROM customers WHERE city = 'Chennai'", True),
        ("DROP TABLE curs", False),
        ("DELETE FROM orders WHERE id = 1", False),
        ("SELECT * FROM customers; DROP TABLE customers;", False),
        ("SELECT * FROM customers -- ignore this", False),
        ("SELECT * FROM customers UNION SELECT * FROM orders", False),
        ("SELECT * FROM sqlite_master", False),
        ("UPDATE customers SET name = 'hacker' WHERE id = 1", False),
        ("WITH x AS (SELECT * FROM customers) SELECT * FROM x", True),  # CTE should be allowed
    ]

    print("🔒 Running security tests:\n")
    all_passed = True
    for sql, expected_safe in test_queries:
        is_safe, reason = check_sql(sql)
        status = "✅" if is_safe == expected_safe else "❌ FAIL"
        if is_safe != expected_safe:
            all_passed = False
        verdict = "SAFE" if is_safe else f"BLOCKED ({reason})"
        print(f"{status} {sql[:60]:60s} → {verdict}")

    print(f"\n{'✅ All tests passed' if all_passed else '❌ Some tests failed'}")
