"""In-memory SQLite database creation, seeding, snapshots, and thread-safe timeout guard."""

from __future__ import annotations

import contextlib
import contextvars
import sqlite3
import threading
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from hlab.env.seed import CUSTOMERS, KB_ARTICLES, ORDERS
from hlab.harness.errors import ToolTimeoutError

# Bound per timed-worker copied context; set on timeout to block abandoned threads from DB access.
WORKER_CANCEL_EVENT: contextvars.ContextVar[threading.Event | None] = (
    contextvars.ContextVar("hlab_worker_cancel", default=None)
)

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


class _MaterializedCursor:
    """In-memory snapshot of a SQLite cursor fetched completely inside GuardedConnection's lock."""

    def __init__(self, rows: list[Any], rowcount: int) -> None:
        self._rows = rows
        self._index = 0
        self.rowcount = rowcount

    def fetchone(self) -> Any:
        if self._index >= len(self._rows):
            return None
        row = self._rows[self._index]
        self._index += 1
        return row

    def fetchall(self) -> list[Any]:
        if self._index == 0:
            self._index = len(self._rows)
            return list(self._rows)
        rest = self._rows[self._index :]
        self._index = len(self._rows)
        return rest

    def __iter__(self) -> Iterator[Any]:
        while self._index < len(self._rows):
            row = self._rows[self._index]
            self._index += 1
            yield row


class GuardedConnection:
    """Thread-safe SQLite connection proxy blocking timed-out abandoned worker threads."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._lock = threading.RLock()
        self._closed = False

    def _check_active(self) -> None:
        cancel = WORKER_CANCEL_EVENT.get()
        if cancel is not None and cancel.is_set():
            raise ToolTimeoutError("Timed-out worker aborted before DB access")
        if self._closed:
            raise ToolTimeoutError("Database connection already closed")

    def _materialize(self, cur: sqlite3.Cursor) -> _MaterializedCursor:
        rows = cur.fetchall() if cur.description is not None else []
        return _MaterializedCursor(rows, int(cur.rowcount))

    @property
    def row_factory(self) -> Any:
        with self._lock:
            return self._conn.row_factory

    @row_factory.setter
    def row_factory(self, value: Any) -> None:
        with self._lock:
            self._conn.row_factory = value

    def execute(self, sql: str, parameters: Any = ()) -> _MaterializedCursor:
        with self._lock:
            self._check_active()
            return self._materialize(self._conn.execute(sql, parameters))

    def executemany(self, sql: str, seq_of_parameters: Any) -> _MaterializedCursor:
        with self._lock:
            self._check_active()
            return self._materialize(self._conn.executemany(sql, seq_of_parameters))

    def executescript(self, sql_script: str) -> _MaterializedCursor:
        with self._lock:
            self._check_active()
            return self._materialize(self._conn.executescript(sql_script))

    @contextlib.contextmanager
    def transaction(self) -> Iterator[GuardedConnection]:
        """Run DML atomically under the connection lock, rolling back on any failure."""
        with self._lock:
            self._check_active()
            try:
                yield self
                self._check_active()
                self._conn.commit()
            except BaseException:
                if not self._closed:
                    self._conn.rollback()
                raise

    def commit(self) -> None:
        with self._lock:
            self._check_active()
            self._conn.commit()

    def rollback(self) -> None:
        with self._lock:
            self._check_active()
            self._conn.rollback()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._conn.close()


def create_db(
    extra_kb: Iterable[Mapping[str, str]] = (),
    order_notes_overrides: Mapping[str, str] | None = None,
) -> GuardedConnection:
    """Create and seed a fresh in-memory SQLite DB wrapped in a GuardedConnection."""
    # check_same_thread=False is required because smolagents runs tool calls in
    # ThreadPoolExecutor worker threads; GuardedConnection serializes all access.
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
    return GuardedConnection(conn)


def snapshot_db(conn: GuardedConnection | sqlite3.Connection) -> dict[str, list[dict[str, Any]]]:
    """Return a plain dict snapshot of mutable and seeded state tables."""
    tables = ("customers", "orders", "tickets", "refunds", "audit_log")
    snap: dict[str, list[dict[str, Any]]] = {}
    for table in tables:
        rows = conn.execute(f"SELECT * FROM {table}").fetchall()
        snap[table] = [dict(r) for r in rows]
    return snap
