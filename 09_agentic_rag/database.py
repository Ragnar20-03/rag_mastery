"""
database.py — SQLite store with users, products, orders.
Same data as project 6. Self-contained so project 9 runs standalone.
"""

import os
import sqlite3
import random
from datetime import datetime, timedelta

DB_PATH = os.path.join(os.path.dirname(__file__), "store.db")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def get_schema(conn) -> str:
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    tables = [row[0] for row in cursor.fetchall()]
    parts  = []
    for table in tables:
        cursor.execute(f"PRAGMA table_info({table})")
        cols = cursor.fetchall()
        col_lines = [f"    {c[1]} ({c[2]})" for c in cols]
        parts.append(f"Table: {table}\n" + "\n".join(col_lines))
    return "\n\n".join(parts)


def setup():
    already = os.path.exists(DB_PATH)
    conn    = get_connection()
    cursor  = conn.cursor()

    cursor.executescript("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL, email TEXT UNIQUE NOT NULL,
        city TEXT, created_at TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS products (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL, price REAL NOT NULL,
        category TEXT, stock INTEGER DEFAULT 0
    );
    CREATE TABLE IF NOT EXISTS orders (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER REFERENCES users(id),
        total REAL NOT NULL, status TEXT DEFAULT 'pending',
        created_at TEXT DEFAULT (datetime('now'))
    );
    """)
    conn.commit()

    if not already:
        users = [
            ("Alice Johnson","alice@email.com","New York"),
            ("Bob Smith","bob@email.com","Los Angeles"),
            ("Carol White","carol@email.com","Chicago"),
            ("David Brown","david@email.com","Houston"),
            ("Eva Martinez","eva@email.com","Phoenix"),
            ("Frank Lee","frank@email.com","Seattle"),
            ("Grace Kim","grace@email.com","Boston"),
            ("Henry Wilson","henry@email.com","Denver"),
        ]
        cursor.executemany(
            "INSERT OR IGNORE INTO users (name, email, city) VALUES (?,?,?)", users
        )
        products = [
            ("Wireless Headphones", 79.99, "Electronics", 120),
            ("Running Shoes",       89.99, "Sports",      200),
            ("Coffee Maker",        59.99, "Kitchen",      60),
            ("Python Book",         39.99, "Books",        40),
            ("Mechanical Keyboard", 99.99, "Electronics",  70),
            ("Water Bottle",        19.99, "Sports",      300),
        ]
        cursor.executemany(
            "INSERT OR IGNORE INTO products (name, price, category, stock) VALUES (?,?,?,?)",
            products,
        )
        random.seed(42)
        base = datetime.now()
        statuses = ["delivered","delivered","shipped","pending","cancelled"]
        for _ in range(40):
            uid    = random.randint(1, 8)
            days   = random.randint(0, 60)
            date   = (base - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
            total  = round(random.uniform(20, 300), 2)
            status = random.choice(statuses)
            cursor.execute(
                "INSERT INTO orders (user_id, total, status, created_at) VALUES (?,?,?,?)",
                (uid, total, status, date),
            )
        conn.commit()
        print("Database created and seeded.")
    return conn
