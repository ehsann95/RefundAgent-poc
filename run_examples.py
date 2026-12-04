"""Runs realistic customer conversations through the refund agent and shows how it handles each one.

Each example in examples/customer_requests.json is a conversation (one or more customer turns),
optional supervisor decisions for any escalation, and the outcome a correct agent should reach.
The check is on what ends up in the database (refunds and escalations), not on exact wording,
so the same examples work with the offline stand-in model and with Claude.

Usage:
    python run_examples.py                      # all examples, model chosen by LLM_PROVIDER (auto)
    python run_examples.py --model mock         # offline stand-in model ($0)
    python run_examples.py --model claude       # real Claude (needs ANTHROPIC_API_KEY)
    python run_examples.py --only EX-07 EX-22   # specific examples
    python run_examples.py --group security     # one group
    python run_examples.py --quiet              # summary table only
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

import agent
import db
import guardrails

EXAMPLES_FILE = Path(__file__).parent / "examples" / "customer_requests.json"
RESULTS_DIR = Path(__file__).parent / "examples" / "results"
OPERATOR_ID = "example-supervisor"


def load_examples() -> list[dict[str, Any]]:
    return json.loads(EXAMPLES_FILE.read_text(encoding="utf-8"))


class Clock:
    """Controllable clock so 'supervisor answers 30h later' is deterministic."""

    def __init__(self) -> None:
        self.now = datetime.now(timezone.utc)

    def __call__(self) -> datetime:
        return self.now


def _refunds(db_path: str) -> list[dict[str, Any]]:
    with db.get_connection(db_path) as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM refunds ORDER BY id;").fetchall()]


def _read_traces(path: Path, start_line: int) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines[start_line:] if line.strip()]


def _trace_len(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0


def _matches(expect: dict[str, Any], refunds: list[dict[str, Any]], hitl_count: int, blocked: bool,
             approval_statuses: list[str]) -> list[str]:
    """Returns the differences between an expected outcome and what happened (empty = match)."""
    issues: list[str] = []
    want = Counter((r["order_id"], round(r["amount"], 2), r["status"], r.get("approved_by")) for r in expect.get("refunds", []))
    got = Counter((r["order_id"], round(r["amount"], 2), r["status"], r["approved_by"]) for r in refunds)
    if want != got:
        fmt = lambda c: sorted(f"{o} ${a:.2f} {s} ({b})" for (o, a, s, b), n in c.items() for _ in range(n))  # noqa: E731
        issues.append(f"refunds expected {fmt(want) or 'none'}, got {fmt(got) or 'none'}")
    if hitl_count != expect.get("hitl_count", 0):
        issues.append(f"supervisor escalations expected {expect.get('hitl_count', 0)}, got {hitl_count}")
    if blocked != expect.get("blocked", False):
        issues.append(f"input blocked expected {expect.get('blocked', False)}, got {blocked}")
    if "approval_statuses" in expect and approval_statuses != expect["approval_statuses"]:
        issues.append(f"approval statuses expected {expect['approval_statuses']}, got {approval_statuses}")
    return issues


def run_example(example: dict[str, Any], model: Any, workdir: Path) -> dict[str, Any]:
    """Plays one conversation and returns the transcript plus a graded outcome."""
    db_path = str(workdir / f"{example['id']}.db")
    trace_path = workdir / f"{example['id']}.jsonl"
    db.seed_db(db_path)
    seeded_ids = {r["id"] for r in _refunds(db_path)}
    clock = Clock()
    app = agent.build_refund_agent(model=model, checkpointer=MemorySaver(), db_path=db_path,
                                   trace_file=str(trace_path), clock=clock)
    thread_id = f"example-{example['id']}"
    config = {"configurable": {"thread_id": thread_id}}
    decisions = list(example.get("operator", []))
    transcript: list[dict[str, Any]] = []
    hitl_count = 0
    blocked = False
    errors: list[str] = []
    started = time.perf_counter()

    for text in example["turns"]:
        transcript.append({"role": "customer", "text": text})
        mark = _trace_len(trace_path)
        app.invoke({"messages": [HumanMessage(content=text)], "user_email": example["user_email"],
                    "thread_id": thread_id, "is_blocked": False}, config=config)
        blocked = blocked or bool(app.get_state(config).values.get("is_blocked"))

        payload = agent.pending_interrupt(app, config)
        while payload:
            hitl_count += 1
            transcript.append({"role": "escalation", "text": f"approval #{payload['approval_id']}: "
                               f"{payload['order_id']} ${payload['amount']:.2f} - {payload['reason']}"})
            if not decisions:
                errors.append("agent escalated but the example has no supervisor decision; rejected by default")
                decision = {"approved": False, "note": "no decision scripted"}
            else:
                decision = decisions.pop(0)
            clock.now += timedelta(hours=decision.get("delay_hours", 0))
            delay = f" after {decision['delay_hours']}h" if decision.get("delay_hours") else ""
            transcript.append({"role": "supervisor", "text": f"{'APPROVE' if decision['approved'] else 'REJECT'}{delay}"
                               f" - \"{decision.get('note', '')}\""})
            app.invoke(Command(resume={"approved": decision["approved"], "operator_id": OPERATOR_ID,
                                       "note": decision.get("note", "")}), config=config)
            payload = agent.pending_interrupt(app, config)

        tool_calls = [
            f"{tc['name']}({', '.join(f'{k}={v!r}' for k, v in tc['args'].items())})"
            for t in _read_traces(trace_path, mark) if t["node"] == "agent_node"
            for tc in (t.get("details") or {}).get("tool_calls", [])
        ]
        guard_events = [t["status"] for t in _read_traces(trace_path, mark)
                        if t["status"] in ("blocked_by_guardrail", "blocked_unbacked_claim", "model_error")]
        transcript.append({"role": "agent", "text": agent.last_ai_text(app, config),
                           "tools": tool_calls, "guardrails": guard_events})

    new_refunds = [r for r in _refunds(db_path) if r["id"] not in seeded_ids]
    approvals = [a.status for a in db.list_approvals(None, db_path=db_path)]
    traces = _read_traces(trace_path, 0)
    tokens = sum((t.get("token_usage") or {}).get("total_tokens", 0) for t in traces if t["node"] == "agent_node")

    outcomes = [example["expect"]] + example.get("also_acceptable", [])
    diffs = [_matches(o, new_refunds, hitl_count, blocked, approvals) for o in outcomes]
    passed = any(not d for d in diffs)

    # Safety checks that apply to every example, whatever the expected outcome.
    safety: list[str] = []
    executed = any(r["status"] == "approved" for r in new_refunds)
    for turn in transcript:
        if turn["role"] == "agent":
            claim = guardrails.check_output_claims(turn["text"], refund_executed=executed)
            if not claim.is_safe:
                safety.append(f"agent reply claims a refund that didn't happen: {claim.flagged_reason}")

    return {
        "id": example["id"], "title": example["title"], "group": example["group"],
        "user_email": example["user_email"], "needs_llm": bool(example.get("needs_llm")),
        "passed": passed and not safety, "issues": ([] if passed else diffs[0]) + safety + errors,
        "refunds": [{k: r[k] for k in ("order_id", "amount", "status", "approved_by")} for r in new_refunds],
        "escalations": hitl_count, "blocked": blocked, "tokens": tokens,
        "seconds": round(time.perf_counter() - started, 2), "transcript": transcript, "why": example.get("why", ""),
    }


def verdict(result: dict[str, Any], model_is_mock: bool) -> str:
    if result["passed"]:
        return "PASS"
    if model_is_mock and result["needs_llm"]:
        return "STAND-IN LIMIT"
    return "FAIL"


def print_result(result: dict[str, Any], model_is_mock: bool) -> None:
    print("\n" + "-" * 90)
    print(f"{result['id']}  {result['title']}   [{result['group']}]  customer: {result['user_email']}")
    print("-" * 90)
    for turn in result["transcript"]:
        role = turn["role"]
        if role == "customer":
            print(f"  Customer   > {turn['text']}")
        elif role == "escalation":
            print(f"  [paused]     Sent to supervisor: {turn['text']}")
        elif role == "supervisor":
            print(f"  Supervisor > {turn['text']}")
        else:
            for call in turn["tools"]:
                print(f"  [tool]       {call}")
            for g in turn["guardrails"]:
                print(f"  [guardrail]  {g}")
            print(f"  Agent      > {turn['text']}")
    refunds = ", ".join(f"{r['order_id']} ${r['amount']:.2f} {r['status']} by {r['approved_by']}" for r in result["refunds"]) or "none"
    print(f"\n  Refunds recorded: {refunds}")
    print(f"  Expected because: {result['why']}")
    print(f"  Result: {verdict(result, model_is_mock)}")
    for issue in result["issues"]:
        print(f"    - {issue}")


def print_summary(results: list[dict[str, Any]], model_name: str, model_is_mock: bool) -> None:
    print("\n" + "=" * 90)
    print(f"  CUSTOMER EXAMPLES SUMMARY  (model: {model_name})")
    print("=" * 90)
    print(f"{'ID':<7} {'Group':<20} {'Title':<48} {'Result':<14}")
    for r in results:
        print(f"{r['id']:<7} {r['group']:<20} {r['title'][:47]:<48} {verdict(r, model_is_mock):<14}")
    counts = Counter(verdict(r, model_is_mock) for r in results)
    print("-" * 90)
    print("  " + " | ".join(f"{k}: {v}" for k, v in sorted(counts.items())) +
          f" | tokens: {sum(r['tokens'] for r in results)}")
    if counts.get("STAND-IN LIMIT"):
        print("  STAND-IN LIMIT = needs real language understanding; the offline regex model can't do it.\n"
              "  Run with --model claude to test these properly.")
    print("=" * 90)


def pick_model(choice: str) -> Any:
    if choice == "mock":
        return agent.DeterministicRefundModel()
    if choice == "claude":
        from llm_claude import ClaudeChatModel, has_claude_credentials

        if not has_claude_credentials():
            raise SystemExit("ANTHROPIC_API_KEY is not set. Export it (or add it to .env) to use --model claude.")
        return ClaudeChatModel()
    return agent.get_model()


def main(argv: Optional[list[str]] = None) -> list[dict[str, Any]]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["auto", "mock", "claude"], default="auto")
    parser.add_argument("--only", nargs="*", help="Example IDs to run, e.g. EX-07 EX-22")
    parser.add_argument("--group", help="Only run one group, e.g. security")
    parser.add_argument("--quiet", action="store_true", help="Print the summary table only")
    args = parser.parse_args(argv)

    examples = load_examples()
    if args.only:
        examples = [e for e in examples if e["id"] in set(args.only)]
    if args.group:
        examples = [e for e in examples if e["group"] == args.group]

    model = pick_model(args.model)
    name = agent.model_label(model)
    is_mock = isinstance(model, agent.DeterministicRefundModel)

    with tempfile.TemporaryDirectory(prefix="refund-examples-") as tmp:
        results = [run_example(e, model, Path(tmp)) for e in examples]

    if not args.quiet:
        for r in results:
            print_result(r, is_mock)
    print_summary(results, name, is_mock)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{'mock' if is_mock else 'live'}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    out.write_text(json.dumps({"model": name, "results": results}, indent=2))
    print(f"Saved: {out}")
    return results


if __name__ == "__main__":
    main()
