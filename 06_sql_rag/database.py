"""
database.py — Creates and seeds the demo SQLite database.

Tables:
  users       — customers
  products    — product catalogue
  orders      — customer orders
  order_items — line items inside each order

Also provides:
  get_connection() — returns sqlite3 connection
  get_schema()     — auto-extracts schema string for LLM prompt
"""

import os
import sqlite3
import random
from datetime import datetime, timedelta

DB_PATH = os.path.join(os.path.dirname(__file__), "store.db")


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row   # rows behave like dicts
    return conn


def get_schema(conn: sqlite3.Connection) -> str:
    """
    Auto-extract schema from the live database.
    This is what we inject into the LLM prompt so it knows
    what tables and columns exist.
    """
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    tables = [row[0] for row in cursor.fetchall()]

    parts = []
    for table in tables:
        cursor.execute(f"PRAGMA table_info({table})")
        columns = cursor.fetchall()
        col_lines = [f"    {col[1]} ({col[2]})" for col in columns]
        parts.append(f"Table: {table}\n" + "\n".join(col_lines))

    return "\n\n".join(parts)


def create_tables(conn: sqlite3.Connection):
    cursor = conn.cursor()

    cursor.executescript("""
    CREATE TABLE IF NOT EXISTS users (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        name        TEXT NOT NULL,
        email       TEXT UNIQUE NOT NULL,
        city        TEXT,
        created_at  TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS products (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        name        TEXT NOT NULL,
        price       REAL NOT NULL,
        category    TEXT,
        stock       INTEGER DEFAULT 0
    );

    CREATE TABLE IF NOT EXISTS orders (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id     INTEGER REFERENCES users(id),
        total       REAL NOT NULL,
        status      TEXT DEFAULT 'pending',
        created_at  TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS order_items (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        order_id    INTEGER REFERENCES orders(id),
        product_id  INTEGER REFERENCES products(id),
        quantity    INTEGER NOT NULL,
        unit_price  REAL NOT NULL
    );
    """)
    conn.commit()


def seed_data(conn: sqlite3.Connection):
    cursor = conn.cursor()

    # ── Users ────────────────────────────────────────────────────────────────
    users = [
        ("Alice Johnson",   "alice@email.com",   "New York"),
        ("Bob Smith",       "bob@email.com",     "Los Angeles"),
        ("Carol White",     "carol@email.com",   "Chicago"),
        ("David Brown",     "david@email.com",   "Houston"),
        ("Eva Martinez",    "eva@email.com",     "Phoenix"),
        ("Frank Lee",       "frank@email.com",   "Philadelphia"),
        ("Grace Kim",       "grace@email.com",   "San Antonio"),
        ("Henry Wilson",    "henry@email.com",   "San Diego"),
        ("Iris Davis",      "iris@email.com",    "Dallas"),
        ("Jack Taylor",     "jack@email.com",    "San Jose"),
        ("Karen Moore",     "karen@email.com",   "Austin"),
        ("Liam Anderson",   "liam@email.com",    "Jacksonville"),
        ("Mia Thomas",      "mia@email.com",     "Fort Worth"),
        ("Noah Jackson",    "noah@email.com",    "Columbus"),
        ("Olivia Harris",   "olivia@email.com",  "Charlotte"),
        ("Paul Martin",     "paul@email.com",    "Seattle"),
        ("Quinn Garcia",    "quinn@email.com",   "Denver"),
        ("Rachel Clark",    "rachel@email.com",  "Boston"),
        ("Sam Lewis",       "sam@email.com",     "Nashville"),
        ("Tara Robinson",   "tara@email.com",    "Portland"),
    ]
    cursor.executemany(
        "INSERT OR IGNORE INTO users (name, email, city) VALUES (?, ?, ?)", users
    )

    # ── Products ─────────────────────────────────────────────────────────────
    products = [
        ("Wireless Headphones",   79.99,  "Electronics",  120),
        ("Bluetooth Speaker",     49.99,  "Electronics",  85),
        ("Running Shoes",         89.99,  "Sports",       200),
        ("Yoga Mat",              29.99,  "Sports",       150),
        ("Coffee Maker",         59.99,  "Kitchen",       60),
        ("Desk Lamp",             34.99,  "Home",          90),
        ("Python Programming Book", 39.99, "Books",        40),
        ("Data Science Handbook", 44.99, "Books",          35),
        ("Mechanical Keyboard",   99.99,  "Electronics",   70),
        ("USB-C Hub",             35.99,  "Electronics",  110),
        ("Water Bottle",          19.99,  "Sports",       300),
        ("Backpack",              55.99,  "Accessories",   80),
        ("Sunglasses",            24.99,  "Accessories",  160),
        ("Notebook Set",          14.99,  "Stationery",   200),
        ("Standing Desk Mat",     49.99,  "Home",          45),
    ]
    cursor.executemany(
        "INSERT OR IGNORE INTO products (name, price, category, stock) VALUES (?, ?, ?, ?)",
        products,
    )

    # ── Orders + order_items ──────────────────────────────────────────────────
    statuses  = ["delivered", "delivered", "delivered", "shipped", "pending", "cancelled"]
    base_date = datetime.now()

    random.seed(42)
    for order_num in range(60):
        user_id    = random.randint(1, 20)
        days_ago   = random.randint(0, 90)
        order_date = (base_date - timedelta(days=days_ago)).strftime("%Y-%m-%d %H:%M:%S")
        status     = random.choice(statuses)

        # 1–3 items per order
        num_items  = random.randint(1, 3)
        items      = []
        total      = 0.0

        product_ids = random.sample(range(1, 16), num_items)
        for pid in product_ids:
            cursor.execute("SELECT price FROM products WHERE id=?", (pid,))
            price = cursor.fetchone()[0]
            qty   = random.randint(1, 3)
            items.append((pid, qty, price))
            total += price * qty

        cursor.execute(
            "INSERT INTO orders (user_id, total, status, created_at) VALUES (?, ?, ?, ?)",
            (user_id, round(total, 2), status, order_date),
        )
        order_id = cursor.lastrowid

        for pid, qty, price in items:
            cursor.execute(
                "INSERT INTO order_items (order_id, product_id, quantity, unit_price) VALUES (?, ?, ?, ?)",
                (order_id, pid, qty, price),
            )

    conn.commit()


def setup_database():
    """Create tables + seed data if DB doesn't exist yet."""
    already_exists = os.path.exists(DB_PATH)
    conn = get_connection()
    create_tables(conn)
    if not already_exists:
        seed_data(conn)
        print(f"Database created and seeded: {DB_PATH}")
    else:
        print(f"Database already exists: {DB_PATH}")
    return conn


if __name__ == "__main__":
    conn = setup_database()
    schema = get_schema(conn)
    print("\n── SCHEMA ──────────────────────")
    print(schema)

    # Quick sanity check
    cursor = conn.cursor()
    for table in ["users", "products", "orders", "order_items"]:
        cursor.execute(f"SELECT COUNT(*) FROM {table}")
        print(f"  {table}: {cursor.fetchone()[0]} rows")
