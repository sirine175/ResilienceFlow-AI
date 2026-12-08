import os
import sqlite3
from pathlib import Path

DB_PATH = Path(
    os.getenv("DB_PATH", "data/banking.db")
)


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_database():
    conn = get_connection()

    try:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS customers (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE
        );

        CREATE TABLE IF NOT EXISTS accounts (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            balance_cents INTEGER NOT NULL
                CHECK(balance_cents >= 0),
            currency TEXT DEFAULT 'TND',
            FOREIGN KEY(customer_id) REFERENCES customers(id)
        );

        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            transaction_type TEXT NOT NULL,
            source_account INTEGER NOT NULL,
            target_account INTEGER,
            amount_cents INTEGER NOT NULL
                CHECK(amount_cents > 0),
            status TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS notifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id INTEGER NOT NULL,
            message TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        INSERT OR IGNORE INTO customers VALUES
            (1, 'Demo Customer 1', 'customer1@example.com'),
            (2, 'Demo Customer 2', 'customer2@example.com'),
            (3, 'Demo Customer 3', 'customer3@example.com');

        INSERT OR IGNORE INTO accounts VALUES
            (101, 1, 500000, 'TND'),
            (102, 2, 350000, 'TND'),
            (103, 3, 800000, 'TND');
        """)

        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    init_database()
    print("Banking database initialized successfully")
