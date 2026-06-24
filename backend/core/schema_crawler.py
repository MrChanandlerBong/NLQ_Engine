"""
schema_crawler.py — reads any database and figures out its structure.

Given a SQLAlchemy engine, this pulls:
  - all table names
  - all columns per table (name + data type)
  - primary keys
  - foreign keys (the relationships between tables)
  - a sample of rows from each table (helps the LLM understand the data)

Output is a clean Python dict that we can later feed to the LLM or store
in our knowledge base.
"""

from sqlalchemy import inspect, text
from backend.core.db_connector import get_engine, get_table_whitelist


def crawl_schema(sample_rows: int = 5) -> dict:
    """
    Crawl the database and return a structured description.
    If a table whitelist is set in db_connector, only those tables are crawled.

    Returns a dict like:
    {
        "tables": {
            "customers": {
                "columns": [{"name": "id", "type": "INTEGER"}, ...],
                "primary_key": ["id"],
                "foreign_keys": [],
                "samples": [{"id": 1, "name": "Aarav", ...}, ...]
            },
            ...
        }
    }
    """
    engine = get_engine()
    inspector = inspect(engine)
    schema = {"tables": {}}

    all_tables = inspector.get_table_names()
    whitelist = get_table_whitelist()

    if whitelist:
        # Case-insensitive matching — DB might return different casing
        whitelist_lower = {t.lower() for t in whitelist}
        tables = [t for t in all_tables if t.lower() in whitelist_lower]
        skipped = len(all_tables) - len(tables)
        if skipped:
            print(f"📋 Whitelist active: {len(tables)} tables selected, {skipped} skipped.")
    else:
        tables = all_tables

    for table_name in tables:
        columns = inspector.get_columns(table_name)
        pk = inspector.get_pk_constraint(table_name)
        fks = inspector.get_foreign_keys(table_name)

        samples = []
        with engine.connect() as conn:
            dialect = engine.dialect.name  # 'mssql', 'postgresql', 'sqlite', 'mysql'

            if dialect == 'mssql':
                query = f"SELECT TOP {sample_rows} * FROM {table_name}"
            else:
                query = f"SELECT * FROM {table_name} LIMIT {sample_rows}"

            result = conn.execute(text(query))
            samples = [dict(row._mapping) for row in result]

        schema["tables"][table_name] = {
            "columns": [{"name": c["name"], "type": str(c["type"])} for c in columns],
            "primary_key": pk.get("constrained_columns", []),
            "foreign_keys": [
                {
                    "column": fk["constrained_columns"],
                    "references_table": fk["referred_table"],
                    "references_column": fk["referred_columns"],
                }
                for fk in fks
            ],
            "samples": samples,
        }

    return schema


if __name__ == "__main__":
    import json
    print("🔍 Crawling the database...\n")
    schema = crawl_schema()

    for table_name, info in schema["tables"].items():
        print(f"📋 Table: {table_name}")
        print(f"   Columns: {[c['name'] for c in info['columns']]}")
        print(f"   PK: {info['primary_key']}")
        if info["foreign_keys"]:
            for fk in info["foreign_keys"]:
                print(f"   FK: {fk['column']} → {fk['references_table']}.{fk['references_column']}")
        print(f"   Sample rows: {len(info['samples'])}")
        print()
