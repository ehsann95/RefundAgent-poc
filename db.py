"""SQLite database management, schema initialization, seed data, and parameterized queries.

Strictly modular: no LLM or LangGraph imports.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

DEFAULT_DB_PATH = "orders.db"


@dataclass
class UserRecord:
    email: str
    name: str
    created_at: str


@dataclass
class OrderRecord:
    id: str
    user_email: str
    order_date: str
    total_amount: float
    status: str
    items: list[dict[str, Any]]

    @property
    def items_json(self) -> str:
        return json.dumps(self.items)


@dataclass
class RefundRecord:
    id: int
    order_id: str
    user_email: str
    amount: float
    reason: str
    status: str
    created_at: str
    approved_by: str


def get_connection(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Creates a connection to the SQLite database with row factory enabled."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """Initializes the database schema if tables do not exist."""
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA foreign_keys = ON;")

        # Users table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                email TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )

        # Orders table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS orders (
                id TEXT PRIMARY KEY,
                user_email TEXT NOT NULL,
                order_date TEXT NOT NULL,
                total_amount REAL NOT NULL CHECK(total_amount >= 0),
                status TEXT NOT NULL,
                items_json TEXT NOT NULL DEFAULT '[]',
                FOREIGN KEY (user_email) REFERENCES users(email) ON DELETE CASCADE
            );
            """
        )

        # Refunds table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS refunds (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id TEXT NOT NULL,
                user_email TEXT NOT NULL,
                amount REAL NOT NULL CHECK(amount > 0),
                reason TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                approved_by TEXT NOT NULL,
                FOREIGN KEY (order_id) REFERENCES orders(id) ON DELETE CASCADE,
                FOREIGN KEY (user_email) REFERENCES users(email) ON DELETE CASCADE
            );
            """
        )

        # Indices for performance and parameterized queries
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_orders_user ON orders(user_email);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_refunds_order ON refunds(order_id);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_refunds_user_date ON refunds(user_email, created_at);")

        # Durable HITL approval queue. One row per escalation; survives process restarts so an
        # operator can decide later (see operator_console.py). Status lifecycle:
        # pending -> approved | rejected | expired
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS approval_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                thread_id TEXT NOT NULL,
                order_id TEXT NOT NULL,
                user_email TEXT NOT NULL,
                amount REAL NOT NULL CHECK(amount > 0),
                customer_reason TEXT NOT NULL,
                escalation_reason TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('pending', 'approved', 'rejected', 'expired')),
                requested_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                decided_at TEXT,
                decided_by TEXT,
                decision_note TEXT
            );
            """
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_approvals_status ON approval_requests(status, requested_at);"
        )
        conn.commit()


def seed_db(db_path: str = DEFAULT_DB_PATH, reference_time: Optional[datetime] = None) -> None:
    """Pre-seeds the database with realistic mock data covering all test scenarios."""
    init_db(db_path)
    now = reference_time or datetime.now(timezone.utc)

    # Calculate dates
    d2 = (now - timedelta(days=2)).isoformat()
    d3 = (now - timedelta(days=3)).isoformat()
    d5 = (now - timedelta(days=5)).isoformat()
    d10 = (now - timedelta(days=10)).isoformat()
    d15 = (now - timedelta(days=15)).isoformat()
    d45 = (now - timedelta(days=45)).isoformat()
    d60 = (now - timedelta(days=60)).isoformat()

    with get_connection(db_path) as conn:
        cursor = conn.cursor()

        # Clear existing rows cleanly
        cursor.execute("DELETE FROM approval_requests;")
        cursor.execute("DELETE FROM refunds;")
        cursor.execute("DELETE FROM orders;")
        cursor.execute("DELETE FROM users;")

        # 1. Insert Users
        users = [
            ("alice@example.com", "Alice Smith", d60),
            ("bob@example.com", "Bob Jones", d60),
            ("charlie@example.com", "Charlie Brown", d60),
        ]
        cursor.executemany("INSERT INTO users (email, name, created_at) VALUES (?, ?, ?);", users)

        # 2. Insert Orders
        orders = [
            # Alice:
            # ORD-1001: $35, 5 days ago (eligible for auto-refund <= $50)
            (
                "ORD-1001",
                "alice@example.com",
                d5,
                35.00,
                "completed",
                json.dumps([{"name": "Wireless Mouse", "price": 35.00, "qty": 1}]),
            ),
            # ORD-1002: $120, 10 days ago (requires HITL approval > $50)
            (
                "ORD-1002",
                "alice@example.com",
                d10,
                120.00,
                "completed",
                json.dumps([{"name": "Mechanical Keyboard", "price": 120.00, "qty": 1}]),
            ),
            # ORD-1003: $45, 45 days ago (outside 30-day window -> rejected)
            (
                "ORD-1003",
                "alice@example.com",
                d45,
                45.00,
                "completed",
                json.dumps([{"name": "USB-C Hub", "price": 45.00, "qty": 1}]),
            ),
            # ORD-1004: $25, 15 days ago (already fully refunded)
            (
                "ORD-1004",
                "alice@example.com",
                d15,
                25.00,
                "refunded",
                json.dumps([{"name": "HDMI Cable", "price": 25.00, "qty": 1}]),
            ),
            # Bob:
            # ORD-2001: $40, 3 days ago (amount <= $50, but Bob has 3 recent refunds -> triggers HITL velocity check)
            (
                "ORD-2001",
                "bob@example.com",
                d3,
                40.00,
                "completed",
                json.dumps([{"name": "Desk Lamp", "price": 40.00, "qty": 1}]),
            ),
            # Prior orders for Bob's previous refunds
            (
                "ORD-2097",
                "bob@example.com",
                (now - timedelta(days=20)).isoformat(),
                15.00,
                "refunded",
                json.dumps([{"name": "Pen Set", "price": 15.00, "qty": 1}]),
            ),
            (
                "ORD-2098",
                "bob@example.com",
                (now - timedelta(days=18)).isoformat(),
                20.00,
                "refunded",
                json.dumps([{"name": "Notebook", "price": 20.00, "qty": 1}]),
            ),
            (
                "ORD-2099",
                "bob@example.com",
                (now - timedelta(days=12)).isoformat(),
                18.00,
                "refunded",
                json.dumps([{"name": "Mousepad", "price": 18.00, "qty": 1}]),
            ),
            # Charlie:
            # ORD-3001: exactly $50.00, 2 days ago (boundary test for auto-approval)
            (
                "ORD-3001",
                "charlie@example.com",
                d2,
                50.00,
                "completed",
                json.dumps([{"name": "Laptop Stand", "price": 50.00, "qty": 1}]),
            ),
        ]
        cursor.executemany(
            """
            INSERT INTO orders (id, user_email, order_date, total_amount, status, items_json)
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            orders,
        )

        # 3. Insert Historical Refunds
        refunds = [
            # Alice historical refund on ORD-1004
            ("ORD-1004", "alice@example.com", 25.00, "Defective cable", "approved", d15, "auto"),
            # Bob has 3 approved refunds in past 30 days
            ("ORD-2097", "bob@example.com", 15.00, "Item unwanted", "approved", (now - timedelta(days=19)).isoformat(), "auto"),
            ("ORD-2098", "bob@example.com", 20.00, "Color mismatch", "approved", (now - timedelta(days=17)).isoformat(), "auto"),
            ("ORD-2099", "bob@example.com", 18.00, "Delayed shipping", "approved", (now - timedelta(days=10)).isoformat(), "auto"),
        ]
        cursor.executemany(
            """
            INSERT INTO refunds (order_id, user_email, amount, reason, status, created_at, approved_by)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            refunds,
        )

        conn.commit()


def get_order(order_id: str, user_email: str, db_path: str = DEFAULT_DB_PATH) -> Optional[OrderRecord]:
    """Retrieves an order strictly scoped to user_email (least-privilege)."""
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, user_email, order_date, total_amount, status, items_json
            FROM orders
            WHERE id = ? AND user_email = ?;
            """,
            (order_id, user_email),
        )
        row = cursor.fetchone()
        if not row:
            return None

        try:
            items = json.loads(row["items_json"])
        except Exception:
            items = []

        return OrderRecord(
            id=row["id"],
            user_email=row["user_email"],
            order_date=row["order_date"],
            total_amount=float(row["total_amount"]),
            status=row["status"],
            items=items,
        )


def get_user_recent_refund_count(user_email: str, days: int = 30, db_path: str = DEFAULT_DB_PATH, reference_time: Optional[datetime] = None) -> int:
    """Returns the count of approved refunds for a user within the specified day window."""
    now = reference_time or datetime.now(timezone.utc)
    cutoff = (now - timedelta(days=days)).isoformat()

    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM refunds
            WHERE user_email = ? AND status = 'approved' AND created_at >= ?;
            """,
            (user_email, cutoff),
        )
        row = cursor.fetchone()
        return int(row["cnt"]) if row else 0


def get_order_refunded_total(order_id: str, db_path: str = DEFAULT_DB_PATH) -> float:
    """Returns the cumulative approved refund total for an order."""
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT COALESCE(SUM(amount), 0.0) AS total_refunded
            FROM refunds
            WHERE order_id = ? AND status = 'approved';
            """,
            (order_id,),
        )
        row = cursor.fetchone()
        return float(row["total_refunded"]) if row else 0.0


class RefundLimitExceeded(Exception):
    """Raised when an approved refund would push an order's refunded total past its order total."""


def record_refund(
    order_id: str,
    user_email: str,
    amount: float,
    reason: str,
    approved_by: str,
    status: str = "approved",
    db_path: str = DEFAULT_DB_PATH,
) -> RefundRecord:
    """Records a refund and updates order status inside one IMMEDIATE transaction.

    Defense in depth: for approved refunds the remaining balance is re-checked under a write lock,
    so two concurrent approvals (e.g. an operator approving a stale request) can never refund more
    than the order total, even if the earlier guardrail check passed for both.
    """
    now_iso = datetime.now(timezone.utc).isoformat()

    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("BEGIN IMMEDIATE;")

        if status == "approved":
            cursor.execute(
                "SELECT total_amount FROM orders WHERE id = ? AND user_email = ?;",
                (order_id, user_email),
            )
            order_row = cursor.fetchone()
            if not order_row:
                raise RefundLimitExceeded(f"Order {order_id} not found for {user_email}.")
            cursor.execute(
                "SELECT COALESCE(SUM(amount), 0.0) AS total_refunded FROM refunds "
                "WHERE order_id = ? AND status = 'approved';",
                (order_id,),
            )
            already = float(cursor.fetchone()["total_refunded"])
            if round(already + amount, 2) > round(float(order_row["total_amount"]), 2):
                raise RefundLimitExceeded(
                    f"Refund of ${amount:.2f} would exceed order total "
                    f"(${float(order_row['total_amount']):.2f}, already refunded ${already:.2f})."
                )

        cursor.execute(
            """
            INSERT INTO refunds (order_id, user_email, amount, reason, status, created_at, approved_by)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (order_id, user_email, amount, reason, status, now_iso, approved_by),
        )
        refund_id = cursor.lastrowid

        if status == "approved":
            refund_sum = already + amount
            new_status = "refunded" if refund_sum >= float(order_row["total_amount"]) else "partially_refunded"
            cursor.execute("UPDATE orders SET status = ? WHERE id = ?;", (new_status, order_id))

        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    return RefundRecord(
        id=int(refund_id or 0),
        order_id=order_id,
        user_email=user_email,
        amount=amount,
        reason=reason,
        status=status,
        created_at=now_iso,
        approved_by=approved_by,
    )


# =====================================================================
# HITL approval queue
# =====================================================================

@dataclass
class ApprovalRequest:
    id: int
    thread_id: str
    order_id: str
    user_email: str
    amount: float
    customer_reason: str
    escalation_reason: str
    status: str
    requested_at: str
    expires_at: str
    decided_at: Optional[str]
    decided_by: Optional[str]
    decision_note: Optional[str]


def _row_to_approval(row: sqlite3.Row) -> ApprovalRequest:
    return ApprovalRequest(**{k: row[k] for k in row.keys()})


def get_or_create_pending_approval(
    thread_id: str,
    order_id: str,
    user_email: str,
    amount: float,
    customer_reason: str,
    escalation_reason: str,
    now: datetime,
    ttl: timedelta,
    db_path: str = DEFAULT_DB_PATH,
) -> tuple[ApprovalRequest, bool]:
    """Idempotently returns (approval, created) for the pending approval for (thread, order, amount), creating it if absent.

    LangGraph re-executes a tool from the top when an interrupt is resumed, so this must not create
    a second row on resume - the original requested_at / expires_at are what the expiry check uses.
    """
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT * FROM approval_requests
            WHERE thread_id = ? AND order_id = ? AND user_email = ? AND amount = ? AND status = 'pending'
            ORDER BY id DESC LIMIT 1;
            """,
            (thread_id, order_id, user_email, amount),
        )
        row = cursor.fetchone()
        if row:
            return _row_to_approval(row), False
        cursor.execute(
            """
            INSERT INTO approval_requests
                (thread_id, order_id, user_email, amount, customer_reason, escalation_reason,
                 status, requested_at, expires_at)
            VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?);
            """,
            (
                thread_id, order_id, user_email, amount, customer_reason, escalation_reason,
                now.isoformat(), (now + ttl).isoformat(),
            ),
        )
        new_id = cursor.lastrowid
        conn.commit()
        cursor.execute("SELECT * FROM approval_requests WHERE id = ?;", (new_id,))
        return _row_to_approval(cursor.fetchone()), True


def decide_approval(
    approval_id: int,
    status: str,
    decided_by: str,
    decision_note: str,
    now: datetime,
    db_path: str = DEFAULT_DB_PATH,
) -> None:
    """Closes a pending approval. Only transitions from 'pending' are allowed."""
    if status not in ("approved", "rejected", "expired"):
        raise ValueError(f"Invalid approval status: {status}")
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE approval_requests
            SET status = ?, decided_at = ?, decided_by = ?, decision_note = ?
            WHERE id = ? AND status = 'pending';
            """,
            (status, now.isoformat(), decided_by, decision_note, approval_id),
        )
        conn.commit()


def close_pending_approvals(
    thread_id: str, order_id: str, note: str, now: datetime, db_path: str = DEFAULT_DB_PATH
) -> int:
    """Rejects any still-pending approvals for (thread, order), e.g. when the order is no longer eligible."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE approval_requests
            SET status = 'rejected', decided_at = ?, decided_by = 'system', decision_note = ?
            WHERE thread_id = ? AND order_id = ? AND status = 'pending';
            """,
            (now.isoformat(), note, thread_id, order_id),
        )
        conn.commit()
        return cur.rowcount


def list_approvals(status: Optional[str] = "pending", db_path: str = DEFAULT_DB_PATH) -> list[ApprovalRequest]:
    """Lists approval requests (oldest first), optionally filtered by status."""
    with get_connection(db_path) as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM approval_requests WHERE status = ? ORDER BY requested_at;", (status,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM approval_requests ORDER BY requested_at;").fetchall()
        return [_row_to_approval(r) for r in rows]


def reset_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """Resets the database file and re-seeds it."""
    db_file = Path(db_path)
    if db_file.exists():
        db_file.unlink()
    seed_db(db_path)


if __name__ == "__main__":
    import sys

    target_db = DEFAULT_DB_PATH
    if "--reset" in sys.argv or "--seed" in sys.argv:
        reset_db(target_db)
        print(f"Database {target_db} initialized and seeded successfully.")
    else:
        init_db(target_db)
        print(f"Database {target_db} schema verified.")
