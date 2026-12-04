"""Turns traces.jsonl into the operational metrics defined in DESIGN_NOTE.md section 9.

Usage:  python trace_report.py [--file traces.jsonl] [--json]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def load(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(round(p * (len(ordered) - 1))))], 2)


def summarize(events: list[dict[str, Any]]) -> dict[str, Any]:
    status = Counter(e["status"] for e in events)
    threads = {e["thread_id"] for e in events}
    latency_by_node: dict[str, list[float]] = defaultdict(list)
    for e in events:
        latency_by_node[e["node"].split(":resumed")[0].split(":interrupt")[0]].append(float(e["latency_ms"]))

    agent_calls = [e for e in events if e["node"] == "agent_node" and e["status"] == "success"]
    tokens = [(e.get("token_usage") or {}) for e in agent_calls]
    models = Counter((e.get("details") or {}).get("model", "unknown") for e in agent_calls)

    refund_outcomes = {
        "auto_approved": status["auto_approved_executed"],
        "escalated_to_human": status["interrupted_for_human_approval"],
        "human_approved": status["human_approved_executed"],
        "human_rejected": status["human_rejected"],
        "approval_expired": status["human_approval_expired"],
        "denied_by_policy_or_guardrail": status["rejected_by_guardrail"] + status["rejected_by_db_constraint"],
        "unauthorized_order_access": status["unauthorized_order_access"] + status["not_found_or_unauthorized"],
    }
    refund_attempts = (
        refund_outcomes["auto_approved"] + refund_outcomes["escalated_to_human"]
        + refund_outcomes["denied_by_policy_or_guardrail"] + status["unauthorized_order_access"]
    )
    decided = refund_outcomes["human_approved"] + refund_outcomes["human_rejected"] + refund_outcomes["approval_expired"]

    def rate(n: int, d: int) -> float:
        return round(100.0 * n / d, 1) if d else 0.0

    return {
        "events": len(events),
        "threads": len(threads),
        "first_event": events[0]["timestamp"] if events else None,
        "last_event": events[-1]["timestamp"] if events else None,
        "models": dict(models),
        "refund_outcomes": refund_outcomes,
        "rates": {
            "auto_approval_rate_pct": rate(refund_outcomes["auto_approved"], refund_attempts),
            "escalation_rate_pct": rate(refund_outcomes["escalated_to_human"], refund_attempts),
            "denial_rate_pct": rate(refund_outcomes["denied_by_policy_or_guardrail"], refund_attempts),
            "human_override_rejection_pct": rate(refund_outcomes["human_rejected"], decided),
            "approval_expiry_pct": rate(refund_outcomes["approval_expired"], decided),
        },
        "guardrails": {
            "input_blocked": status["blocked_by_guardrail"],
            "input_passed": sum(1 for e in events if e["node"] == "input_guardrail" and e["status"] == "passed"),
            "output_claims_blocked": status["blocked_unbacked_claim"],
            "model_errors": status["model_error"],
        },
        "tokens": {
            "model_calls": len(agent_calls),
            "input": sum(t.get("prompt_tokens", 0) for t in tokens),
            "output": sum(t.get("completion_tokens", 0) for t in tokens),
            "total": sum(t.get("total_tokens", 0) for t in tokens),
            "avg_per_call": round(sum(t.get("total_tokens", 0) for t in tokens) / len(tokens), 1) if tokens else 0,
        },
        "latency_ms": {
            node: {"count": len(v), "p50": percentile(v, 0.5), "p95": percentile(v, 0.95), "max": round(max(v), 2)}
            for node, v in sorted(latency_by_node.items())
        },
    }


def print_report(s: dict[str, Any]) -> None:
    print("=" * 70)
    print("  TRACE REPORT")
    print("=" * 70)
    print(f"Events: {s['events']}  Threads: {s['threads']}  Window: {s['first_event']} -> {s['last_event']}")
    print(f"Models: {s['models']}")
    print("\nRefund outcomes:")
    for k, v in s["refund_outcomes"].items():
        print(f"  {k:<32} {v}")
    print("\nRates (%):")
    for k, v in s["rates"].items():
        print(f"  {k:<32} {v}")
    print("\nGuardrails:")
    for k, v in s["guardrails"].items():
        print(f"  {k:<32} {v}")
    t = s["tokens"]
    print(f"\nTokens: {t['total']} total ({t['input']} in / {t['output']} out) over {t['model_calls']} model calls, "
          f"avg {t['avg_per_call']}/call")
    print("\nLatency by node (ms):")
    for node, v in s["latency_ms"].items():
        print(f"  {node:<32} n={v['count']:<5} p50={v['p50']:<10} p95={v['p95']:<10} max={v['max']}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", default="traces.jsonl")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON instead of a table.")
    args = parser.parse_args()
    summary = summarize(load(Path(args.file)))
    print(json.dumps(summary, indent=2) if args.json else "")
    if not args.json:
        print_report(summary)
