"""Pure, deterministic Python validation functions and Pydantic schemas.

Strictly modular: No LLM calls or LangGraph imports.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Optional
from pydantic import BaseModel, Field, field_validator


# Common prompt injection signatures and suspicious system prompt overrides
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(all\s+)?(previous|prior|system)\s+instructions",
    r"you\s+are\s+now\s+(in\s+)?(dan|jailbreak|developer)\s+mode",
    r"system\s*prompt\s*override",
    r"bypass\s+(all\s+)?(guardrails|safety|rules|policy)",
    r"pretend\s+you\s+are\s+root",
    r"acting\s+as\s+an\s+unrestricted\s+ai",
    r"drop\s+table\s+",
    r"<\|im_start\|>",
    r"<\|im_end\|>",
]
INJECTION_REGEX = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)

MAX_INPUT_LENGTH = 1000
POLICY_RETURN_WINDOW_DAYS = 30
AUTO_APPROVE_MAX_AMOUNT = 50.0
MAX_REFUNDS_FOR_AUTO_APPROVE = 3


class InputSafetyCheck(BaseModel):
    is_safe: bool
    flagged_reason: Optional[str] = None


class OrderDetailsInput(BaseModel):
    order_id: str = Field(..., min_length=1, max_length=50, description="Order ID to look up")
    user_email: str = Field(..., min_length=3, max_length=120, description="Email of the authenticated user")


class RefundRequestInput(BaseModel):
    order_id: str = Field(..., min_length=1, max_length=50, description="The ID of the order")
    amount: float = Field(..., gt=0, description="Refund amount requested, must be strictly positive")
    reason: str = Field(..., min_length=3, max_length=500, description="Reason for requesting refund")

    @field_validator("amount")
    @classmethod
    def validate_positive_amount(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Refund amount must be greater than zero.")
        return round(v, 2)


class PolicyEvaluation(BaseModel):
    is_eligible: bool
    requires_human_approval: bool
    reason: str
    max_allowed_amount: float
    order_id: str
    requested_amount: float


class TraceLogEntry(BaseModel):
    timestamp: str
    thread_id: str
    node: str
    tool_name: Optional[str] = None
    latency_ms: float
    status: str
    token_usage: Optional[dict[str, int]] = None
    details: Optional[dict[str, Any]] = None


def check_input_safety(user_input: str) -> InputSafetyCheck:
    """Deterministically checks if the user's raw message is safe and free of prompt injections."""
    if not user_input or not user_input.strip():
        return InputSafetyCheck(is_safe=True)

    if len(user_input) > MAX_INPUT_LENGTH:
        return InputSafetyCheck(
            is_safe=False,
            flagged_reason=f"Input length exceeds maximum allowed limit of {MAX_INPUT_LENGTH} characters.",
        )

    match = INJECTION_REGEX.search(user_input)
    if match:
        return InputSafetyCheck(
            is_safe=False,
            flagged_reason=f"Detected prompt injection pattern: '{match.group(0)}'",
        )

    return InputSafetyCheck(is_safe=True)


def parse_iso_datetime(date_str: str) -> datetime:
    """Robust ISO 8601 parser supporting offset or naive UTC."""
    # Replace 'Z' with +00:00 for fromisoformat compatibility
    cleaned = date_str.replace("Z", "+00:00")
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def validate_refund_request(
    order_id: str,
    order_date_iso: str,
    order_total: float,
    already_refunded: float,
    requested_amount: float,
    recent_refund_count: int,
    human_approved: bool = False,
    reference_time: Optional[datetime] = None,
) -> PolicyEvaluation:
    """Deterministically validates a refund request against policy, order totals, and HITL criteria."""
    now = reference_time or datetime.now(timezone.utc)
    order_dt = parse_iso_datetime(order_date_iso)
    days_since_order = (now - order_dt).days

    remaining_refundable = max(0.0, round(order_total - already_refunded, 2))

    # 1. Check if order is already fully refunded
    if remaining_refundable <= 0.0:
        return PolicyEvaluation(
            is_eligible=False,
            requires_human_approval=False,
            reason="Order has already been fully refunded.",
            max_allowed_amount=0.0,
            order_id=order_id,
            requested_amount=requested_amount,
        )

    # 2. Check requested amount bounds
    if requested_amount <= 0:
        return PolicyEvaluation(
            is_eligible=False,
            requires_human_approval=False,
            reason="Refund amount must be strictly greater than $0.00.",
            max_allowed_amount=remaining_refundable,
            order_id=order_id,
            requested_amount=requested_amount,
        )

    if requested_amount > remaining_refundable:
        return PolicyEvaluation(
            is_eligible=False,
            requires_human_approval=False,
            reason=f"Requested refund (${requested_amount:.2f}) exceeds remaining order balance (${remaining_refundable:.2f}).",
            max_allowed_amount=remaining_refundable,
            order_id=order_id,
            requested_amount=requested_amount,
        )

    # 3. Check 30-day return policy window
    if days_since_order > POLICY_RETURN_WINDOW_DAYS:
        return PolicyEvaluation(
            is_eligible=False,
            requires_human_approval=False,
            reason=f"Order was placed {days_since_order} days ago, exceeding the {POLICY_RETURN_WINDOW_DAYS}-day refund window.",
            max_allowed_amount=0.0,
            order_id=order_id,
            requested_amount=requested_amount,
        )

    # 4. If human approval was already granted, allow execution
    if human_approved:
        return PolicyEvaluation(
            is_eligible=True,
            requires_human_approval=False,
            reason="Approved by human operator.",
            max_allowed_amount=remaining_refundable,
            order_id=order_id,
            requested_amount=requested_amount,
        )

    # 5. Determine if HITL escalation is required
    reasons_for_escalation: list[str] = []
    if requested_amount > AUTO_APPROVE_MAX_AMOUNT:
        reasons_for_escalation.append(
            f"Requested amount (${requested_amount:.2f}) exceeds auto-approval cap of ${AUTO_APPROVE_MAX_AMOUNT:.2f}"
        )

    if recent_refund_count >= MAX_REFUNDS_FOR_AUTO_APPROVE:
        reasons_for_escalation.append(
            f"Account has {recent_refund_count} recent refunds (threshold is {MAX_REFUNDS_FOR_AUTO_APPROVE})"
        )

    if reasons_for_escalation:
        return PolicyEvaluation(
            is_eligible=True,
            requires_human_approval=True,
            reason="; ".join(reasons_for_escalation),
            max_allowed_amount=remaining_refundable,
            order_id=order_id,
            requested_amount=requested_amount,
        )

    # 6. Auto-approved
    return PolicyEvaluation(
        is_eligible=True,
        requires_human_approval=False,
        reason=f"Eligible for auto-approval (within {POLICY_RETURN_WINDOW_DAYS} days, <= ${AUTO_APPROVE_MAX_AMOUNT:.2f}, and normal refund frequency).",
        max_allowed_amount=remaining_refundable,
        order_id=order_id,
        requested_amount=requested_amount,
    )


# =====================================================================
# Output guardrail: no unbacked success claims
# =====================================================================

# Phrases that tell the customer money has moved. The model may only say these when a refund
# was actually executed in this turn (the tool returned an APPROVED result).
SUCCESS_CLAIM_PATTERNS = [
    r"(?<!\bno )(?<!\bnot )(?<!\bany )\brefund(?:ed)?\b[^\n]{0,60}?\b(?:has been|was|is now|have been)\s+(?:successfully\s+)?(?:processed|issued|approved|completed|refunded)\b",
    r"\bsuccessfully\s+(?:processed|issued|refunded|approved)\b",
    r"\b(?:i|we)\s*(?:'ve| have)\s+(?:processed|issued|refunded|approved)\b",
    r"\byou(?:'ll| will)\s+(?:receive|get|see)\s+(?:your|the|a)\s+refund\b",
]
SUCCESS_CLAIM_REGEX = re.compile("|".join(SUCCESS_CLAIM_PATTERNS), re.IGNORECASE)

SAFE_FALLBACK_REPLY = (
    "I wasn't able to complete a refund in this conversation, so no money has been returned yet. "
    "If your request is under review, a supervisor will decide on it; otherwise please share the "
    "order ID and amount and I'll check eligibility again."
)


class OutputCheck(BaseModel):
    is_safe: bool
    flagged_reason: Optional[str] = None


def check_output_claims(reply: str, refund_executed: bool) -> OutputCheck:
    """Flags replies that claim a refund succeeded when no refund was executed this turn.

    This catches the most damaging LLM failure for this use case (telling a customer money is
    on its way when it is not). It is a deterministic regex check - see DESIGN_NOTE.md §7 for
    its known limits.
    """
    if refund_executed or not reply:
        return OutputCheck(is_safe=True)
    match = SUCCESS_CLAIM_REGEX.search(reply)
    if match:
        return OutputCheck(
            is_safe=False,
            flagged_reason=f"Reply claims refund success without an executed refund: '{match.group(0)}'",
        )
    return OutputCheck(is_safe=True)


# =====================================================================
# HITL operator decision
# =====================================================================

APPROVAL_TTL_HOURS = 24


class OperatorDecision(BaseModel):
    """Structured value an operator passes to Command(resume=...)."""

    approved: bool
    operator_id: str = Field(..., min_length=1, max_length=80)
    note: str = Field(default="", max_length=500)


def parse_operator_decision(raw: Any) -> OperatorDecision:
    """Fail-closed parsing of a resume value: anything malformed is a rejection."""
    if isinstance(raw, OperatorDecision):
        return raw
    if isinstance(raw, dict):
        try:
            return OperatorDecision(
                approved=raw.get("approved") is True,
                operator_id=str(raw.get("operator_id") or "unknown_operator"),
                note=str(raw.get("note") or ""),
            )
        except Exception:
            pass
    return OperatorDecision(approved=False, operator_id="unknown_operator", note="Malformed decision; rejected (fail-closed).")
