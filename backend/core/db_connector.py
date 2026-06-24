"""
db_connector.py — handles database connections.

SQLAlchemy handles the connection — swap DB by calling set_db_url().
Supports any SQLAlchemy-compatible database: PostgreSQL, MySQL, MSSQL, SQLite.
"""

from sqlalchemy import create_engine, text
from pathlib import Path

DB_PATH = Path(__file__).parent / "sample_company.db"
DB_URL = f"sqlite:///{DB_PATH}"

_active_url: str = DB_URL   # defaults to sample DB — overwritten by set_db_url()
_engine = None
_table_whitelist: list[str] | None = None  # None = all tables, list = only these


def set_db_url(url: str) -> None:
    """Point the engine at a new database. Resets the cached engine."""
    global _active_url, _engine
    _active_url = url
    _engine = None


def set_table_whitelist(tables: list[str] | None) -> None:
    """Set which tables to include. None = all tables."""
    global _table_whitelist
    _table_whitelist = tables


def get_table_whitelist() -> list[str] | None:
    """Return the current whitelist (None = all tables)."""
    return _table_whitelist


def get_engine():
    """Return the cached engine, creating it only when needed."""
    global _engine
    if _engine is None:
        _engine = create_engine(_active_url)
    return _engine


def run_query(sql: str):
    """Execute a SQL query and return results as a list of dicts."""
    engine = get_engine()
    with engine.connect() as conn:
        result = conn.execute(text(sql))
        rows = [dict(row._mapping) for row in result]
    return rows


def seed_sample_data():
    """Create the fake company DB if it doesn't exist yet."""
    if DB_PATH.exists():
        print(f" Sample DB already exists at: {DB_PATH}")
        return

    print(f"📦 Creating sample company DB at: {DB_PATH}")
    engine = get_engine()

    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE customers (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT,
                city TEXT,
                signup_date DATE
            )
        """))
        conn.execute(text("""
            CREATE TABLE products (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                category TEXT,
                price REAL
            )
        """))
        conn.execute(text("""
            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                customer_id INTEGER,
                product_id INTEGER,
                quantity INTEGER,
                order_date DATE,
                total REAL,
                FOREIGN KEY (customer_id) REFERENCES customers(id),
                FOREIGN KEY (product_id) REFERENCES products(id)
            )
        """))

        conn.execute(text("""
            INSERT INTO customers (name, email, city, signup_date) VALUES
            ('Aarav Sharma', 'aarav@example.com', 'Chennai', '2024-01-15'),
            ('Priya Patel', 'priya@example.com', 'Mumbai', '2024-02-20'),
            ('Rohan Mehta', 'rohan@example.com', 'Bangalore', '2024-03-05'),
            ('Sneha Iyer', 'sneha@example.com', 'Chennai', '2024-03-22'),
            ('Vikram Singh', 'vikram@example.com', 'Delhi', '2024-04-10')
        """))
        conn.execute(text("""
            INSERT INTO products (name, category, price) VALUES
            ('Wireless Mouse', 'Electronics', 899),
            ('Yoga Mat', 'Fitness', 1299),
            ('Coffee Beans 500g', 'Grocery', 649),
            ('Bluetooth Speaker', 'Electronics', 2499),
            ('Notebook Set', 'Stationery', 349)
        """))
        conn.execute(text("""
            INSERT INTO orders (customer_id, product_id, quantity, order_date, total) VALUES
            (1, 1, 2, '2024-05-01', 1798),
            (2, 4, 1, '2024-05-03', 2499),
            (1, 3, 3, '2024-05-10', 1947),
            (3, 2, 1, '2024-05-12', 1299),
            (4, 5, 5, '2024-05-15', 1745),
            (2, 1, 1, '2024-05-20', 899),
            (5, 4, 2, '2024-05-22', 4998),
            (1, 2, 1, '2024-06-01', 1299)
        """))

    print("✅ Sample DB created with customers, products, orders.")


if __name__ == "__main__":
    seed_sample_data()
    print("\nQuick test — listing all customers:")
    customers = run_query("SELECT * FROM customers")
    for c in customers:
        print(f"  {c}")
