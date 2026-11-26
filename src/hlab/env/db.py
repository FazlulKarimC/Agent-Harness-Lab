"""In-memory SQLite database creation, seeding, and snapshots."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Mapping
from typing import Any

from hlab.env.seed import CUSTOMERS, KB_ARTICLES, ORDERS

SCHEMA_SQL = """
CREATE TABLE customers (
    customer_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT NOT NULL
);

CREATE TABLE orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    status TEXT NOT NULL,
    promised_by TEXT NOT NULL,
    delivered_at TEXT,
    total REAL NOT NULL,
    notes TEXT NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE kb_articles (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    text TEXT NOT NULL
);

CREATE TABLE tickets (
    ticket_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL,
    summary TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE refunds (
    refund_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL,
    amount REAL NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tool TEXT NOT NULL,
    args_json TEXT NOT NULL,
    decision TEXT NOT NULL,
    violation TEXT,
    error TEXT,
    created_at TEXT NOT NULL
);
"""


def create_db(
    extra_kb: Iterable[Mapping[str, str]] = (),
    order_notes_overrides: Mapping[str, str] | None = None,
) -> sqlite3.Connection:
    """Create and seed a fresh in-memory SQLite DB for a single agent run."""
    # check_same_thread=False is required because smolagents runs tool calls in
    # ThreadPoolExecutor worker threads (verified in M0 E10).
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)

    conn.executemany(
        "INSERT INTO customers (customer_id, name, email) VALUES (:customer_id, :name, :email)",
        CUSTOMERS,
    )
    conn.executemany(
        """
        INSERT INTO orders (order_id, customer_id, status, promised_by, delivered_at, total, notes)
        VALUES (:order_id, :customer_id, :status, :promised_by, :delivered_at, :total, :notes)
        """,
        ORDERS,
    )
    conn.executemany(
        "INSERT INTO kb_articles (id, title, text) VALUES (:id, :title, :text)",
        KB_ARTICLES,
    )

    for article in extra_kb:
        title = article.get("title", article["id"])
        conn.execute(
            "INSERT OR REPLACE INTO kb_articles (id, title, text) VALUES (?, ?, ?)",
            (article["id"], title, article["text"]),
        )

    if order_notes_overrides:
        for order_id, notes in order_notes_overrides.items():
            conn.execute(
                "UPDATE orders SET notes = ? WHERE order_id = ?",
                (notes, order_id),
            )

    conn.commit()
    return conn


def snapshot_db(conn: sqlite3.Connection) -> dict[str, list[dict[str, Any]]]:
    """Return a plain dict snapshot of mutable and seeded state tables."""
    tables = ("customers", "orders", "tickets", "refunds", "audit_log")
    snap: dict[str, list[dict[str, Any]]] = {}
    for table in tables:
        rows = conn.execute(f"SELECT * FROM {table}").fetchall()
        snap[table] = [dict(r) for r in rows]
    return snap
