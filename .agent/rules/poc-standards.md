# Workspace Rules: Python LangGraph Agentic PoC

## 1. Architecture & Modularity

- Maintain strict separation of concerns across four core modules:
  - `db.py`: SQLite schema initialization, seed data, and parameterized query helpers only. No LLM or LangGraph imports.
  - `guardrails.py`: Pure, deterministic Python validation functions and Pydantic schemas. No LLM calls.
  - `agent.py`: LangGraph state definition, node functions, tool bindings, HITL `interrupt()` logic, and JSONL trace logging.
  - `evals.py`: `pytest` evaluation suite and golden dataset runner.
- Keep functions small, single-purpose, and testable in isolation. Avoid global mutable state outside of explicit LangGraph state/checkpointers.

## 2. Strict Typing & Data Validation

- Target **Python 3.11+** and require explicit type annotations on all function parameters, return types, and class attributes.
- Use `TypedDict` with `Annotated` reducers (e.g., `add_messages`) for LangGraph `State`.
- Use **Pydantic v2 (`BaseModel`)** for all tool input schemas (`args_schema`), structured outputs, and configuration objects.
- Never use bare `dict` or `Any` for domain objects (orders, refund requests, policy results, trace logs).

## 3. Safe Tool-Calling & Guardrails

- **Least Privilege:** Scope all read tools (`get_order_details`) strictly to the authenticated `user_email` in state—never allow the LLM to query arbitrary user IDs or emails.
- **Deterministic Enforcement:** Every write tool (`issue_refund`) MUST invoke `guardrails.py` checks _before_ executing any database mutation:
  - Verify `amount > 0` and `amount <= order_total`.
  - Enforce the hard-coded `$50` auto-approval cap unless an explicit, well-formed operator approval (`{"approved": True, "operator_id": ...}`) is received through the HITL `interrupt()` resume value.
- **SQL Safety:** Always use parameterized SQLite queries (`?` placeholders). Never interpolate LLM outputs or user strings into SQL via f-strings or string concatenation.
- **Input Sanitization:** Run deterministic prompt-injection and input-length checks before passing user messages to tool-calling nodes.

## 4. Human-in-the-Loop (HITL) Conventions

- Use LangGraph's native `interrupt()` paired with a checkpointer (`MemorySaver` or `SqliteSaver`) and a unique `thread_id` per session.
- Trigger `interrupt()` whenever `amount > 50` OR `recent_refund_count >= 3`.
- Surface a clear, structured payload to the CLI operator (order ID, user email, requested amount, reason for escalation) and require an explicit `approve` or `reject` decision before resuming.

## 5. Observability & Error Handling

- Log every agent run to a local `traces.jsonl` file with structured fields: `timestamp`, `thread_id`, `node`, `tool_name`, `latency_ms`, `status`, and `token_usage`.
- Never log API keys, full credit card numbers, or raw environment variables.
- Catch tool and API exceptions gracefully—return structured error messages to the graph state rather than crashing the CLI loop.

## 6. Testing & Dependencies

- Keep dependencies minimal and 100% free-tier compatible (`langgraph`, `langchain-google-genai`, `pydantic`, `python-dotenv`, `pytest`).
- Load all secrets from `.env` via `python-dotenv` and ensure `.env`, `orders.db`, and `traces.jsonl` are listed in `.gitignore`.
- Every guardrail rule and HITL branch must have a corresponding deterministic test case in `evals.py`.
