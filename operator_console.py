"""Supervisor console for the asynchronous HITL queue.

The customer CLI (agent.py) can defer an escalation ("[l]ater"). The paused LangGraph thread is
kept in checkpoints.db and the request in the approval_requests table, so a supervisor can decide
here - even after the customer's process has exited.

Usage:
    python operator_console.py                 # interactive: list pending, decide one by one
    python operator_console.py --list          # list pending approvals only
    OPERATOR_ID=sup-42 python operator_console.py
"""

from __future__ import annotations

import argparse
import os
from typing import Any

from langgraph.types import Command

import agent
import db


def decide(app: Any, approval: db.ApprovalRequest, approved: bool, operator_id: str, note: str,
           db_path: str = db.DEFAULT_DB_PATH) -> str:
    """Resumes the paused thread with the operator's decision; returns the customer-facing reply."""
    config = {"configurable": {"thread_id": approval.thread_id}}
    if agent.pending_interrupt(app, config) is None:
        db.decide_approval(approval.id, "rejected", "system", "Orphaned: no paused thread found", agent.utc_now(),
                           db_path=db_path)
        return "(no paused conversation found for this request - closed as rejected)"
    app.invoke(Command(resume={"approved": approved, "operator_id": operator_id, "note": note}), config=config)
    return agent.last_ai_text(app, config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="Only list pending approvals.")
    args = parser.parse_args()

    db.init_db()
    pending = db.list_approvals("pending")
    if not pending:
        print("No pending approvals.")
        return

    print(f"{'ID':<5} {'Order':<10} {'Customer':<22} {'Amount':>9}  {'Expires (UTC)':<26} Escalated for")
    for a in pending:
        print(f"{a.id:<5} {a.order_id:<10} {a.user_email:<22} {a.amount:>9.2f}  {a.expires_at[:26]:<26} {a.escalation_reason}")
    if args.list:
        return

    operator_id = os.getenv("OPERATOR_ID") or input("\nOperator ID: ").strip() or "console-supervisor"
    app = agent.build_refund_agent(model=agent.get_model(), checkpointer=agent.open_sqlite_checkpointer())

    for a in pending:
        print(f"\n#{a.id} {a.order_id} ${a.amount:.2f} for {a.user_email} - customer said: {a.customer_reason}")
        choice = input("Approve? [y]es / [n]o / [s]kip: ").strip().lower()
        if choice in ("s", "skip", ""):
            continue
        note = input("Decision note (optional): ").strip()
        reply = decide(app, a, choice in ("y", "yes"), operator_id, note)
        print(f"Customer will see > {reply}")


if __name__ == "__main__":
    main()
