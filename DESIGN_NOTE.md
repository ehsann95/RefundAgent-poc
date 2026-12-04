# Design Note: Automated Refund Agent

| | |
|---|---|
| **Version** | 2.0 |
| **Status** | In review: awaiting reviewer sign-off (§14) |
| **Author** | Ahsan Nazir |
| **Last updated** | 2026-12-01 |
| **Validated by** | Working PoC in this repository (`agent.py`, `evals.py`) |
| **Supersedes** | v1 (single-page outline, 2026-11) |

---

## 1. Summary

A single LangGraph agent handles e-commerce refund requests in chat. The LLM handles the conversation and decides which tool to call. **Everything that moves money is decided by deterministic code**: identity scoping, policy limits, escalation rules and a database-level balance check. Refunds over $50, or from accounts with 3+ recent refunds, pause for a human supervisor through LangGraph `interrupt()`. The pause is backed by a durable approval queue with operator identity and a 24-hour expiry. Every step is traced to JSONL, and the solution is validated by a 78-test suite. That suite includes a 15-scenario golden dataset and 22 realistic customer conversations, run offline against a deterministic stand-in model and, opt-in, live against Claude.

**Key decision:** single agent, deterministic guardrails, human approval above a money threshold. The model is trusted with *language* but never with *authority*.

## 2. Problem, scope and non-goals

**Problem.** Refund requests are high-volume and repetitive, but an unconstrained LLM with a refund tool creates three risks: it may approve refunds it shouldn't, it can be talked into overriding policy, and it can be pointed at other customers' orders.

**In scope (PoC):** chat refund requests for an authenticated customer; policy lookup; order lookup; auto-approval under policy; human escalation; an audit trail; an evaluation harness.

**Non-goals:** real payment-gateway integration, real authentication (the CLI takes an email as the "authenticated" identity), returns logistics, multilingual support, and a production approver UI. These are listed in §12 with their production path.

**Policy being automated**

| Rule | Value |
|---|---|
| Refund window | ≤ 30 days from order date |
| Auto-approval cap | ≤ $50.00 per refund |
| Velocity threshold | < 3 approved refunds in the last 30 days for auto-approval |
| Hard limits | amount > 0; amount ≤ order total − already refunded |

## 3. Architecture

```mermaid
flowchart TD
    C([Customer message]) --> IG[input_guardrail<br/>length + injection regex]
    IG -->|blocked: text redacted from state| END1([Safe refusal])
    IG -->|clean| A[agent_node<br/>LLM: Claude / Gemini / offline stand-in]
    A -->|tool calls| T[tools<br/>identity injected from state]
    T --> A
    A -->|final reply| OG[output_guardrail<br/>no unbacked 'refund issued' claims]
    OG --> END2([Reply to customer])

    T -->|issue_refund| V{validate_refund_request<br/>deterministic policy}
    V -->|ineligible| D[Denied with reason]
    V -->|≤ $50 and < 3 recent| R[(record_refund<br/>DB balance re-check)]
    V -->|> $50 or ≥ 3 recent| Q[(approval_requests<br/>pending, expires 24h)]
    Q --> I[[interrupt: graph paused<br/>checkpointed]]
    I -->|operator: CLI or operator_console.py| OD{decision}
    OD -->|approved, in time| R
    OD -->|rejected| RJ[Rejected, audited]
    OD -->|after expiry| EX[Expired, fail closed]
```

| Component | File | Responsibility |
|---|---|---|
| Data layer | `db.py` | SQLite schema, seed data, user-scoped queries, transactional `record_refund`, approval queue. No LLM imports. |
| Guardrails | `guardrails.py` | Pure functions: input safety, refund policy, output-claim check, operator-decision parsing. No LLM imports. |
| Agent | `agent.py` | LangGraph graph, tools, HITL, tracing, model selection, customer CLI. |
| Claude adapter | `llm_claude.py` | Claude via the official Anthropic SDK: thinking-block replay, token usage, refusal handling, server-side fallback. |
| Operator console | `operator_console.py` | Lists pending approvals and resumes paused threads, from a separate process. |
| Evaluation | `evals.py`, `golden_dataset.json` | Unit, graph and golden-dataset evals; offline and live modes; scorecard JSON. |
| Observability | `trace_report.py` | Turns `traces.jsonl` into operational metrics. |

**Model choice.** The default live model is **Claude Opus 5.5** (`claude-opus-5-5`) at `effort: medium`, through the Anthropic SDK with server-side refusal fallback enabled. The reasoning is mostly conversational (reading intent, choosing a tool), so medium effort is enough, and the deterministic layers mean a stronger model is not a safety requirement. Gemini (`gemini-2.5-flash`) remains as a free-tier alternative, and a deterministic stand-in model runs the whole graph offline at $0. Selection is controlled by `LLM_PROVIDER` (`auto` picks Claude if credentials exist).

## 4. Single vs. multi-agent rationale

**Decision: single agent with deterministic tools.**

| Option | Shape | Latency / cost | Main failure modes | Auditability | Verdict |
|---|---|---|---|---|---|
| **A. Single agent + deterministic guardrails** *(chosen)* | 1 LLM loop, 3 tools, policy in code | 1–3 model calls per request | Misread intent (wrong amount/order) | One trace per thread; decisions made in code | ✅ Fits a linear workflow |
| B. Router + specialist agents (policy agent, order agent, refund agent) | 3–4 LLMs passing messages | 2–4× calls and tokens | Hand-off loss, agents disagreeing, prompt injection spreading between agents | Decision spread across agents | ❌ Complexity without accuracy gain |
| C. Maker–checker (agent proposes, second "reviewer" LLM approves) | 2 LLMs | ~2× calls | Both models fooled by the same input; probabilistic approval of money | Harder: an LLM is the control | ❌ A human or code is the right checker for money |
| D. No agent: form + rules engine | 0 LLMs | Cheapest | Poor UX for free-text requests | Excellent | ⚖️ Valid baseline; the agent adds natural-language intake |

**Why A:** the task is a short, linear procedure (understand request → look up order → apply policy → execute or escalate). Each step either needs language understanding (one model is enough) or must be deterministic (code, not a second model). Splitting it across agents adds hand-offs where context is lost and gives injected text more paths to travel, without improving the money decision, which never belonged to an LLM anyway.

**Revisit multi-agent if:** (1) the scope grows to several independent domains, such as returns logistics, fraud investigation and dispute evidence gathering, each with its own tools and context; (2) a sub-task needs long, context-heavy research, such as reviewing order history across many systems, that would crowd the main loop's context; or (3) tool count passes ~15–20 and tool-selection accuracy drops in evals.

## 5. Tool and permission design

**Principals and what each may do**

| Principal | Can | Cannot |
|---|---|---|
| Customer | Send chat messages | Choose their identity (it comes from the session), see other customers' data |
| LLM | Call the 3 tools with `order_id`, `amount`, `reason` | Supply or change `user_email`; bypass policy; approve escalations; touch SQL |
| Operator (supervisor) | Approve or reject pending escalations, with identity and note | Change the amount or order of a request (re-request instead) |
| System (code) | Enforce policy, write refunds, expire approvals | n/a |

**Tool matrix**

| Tool | Access | Model-visible args | Identity binding | Risk tier | Guard before side effect | Side effect |
|---|---|---|---|---|---|---|
| `check_return_policy` | Read, static | none | n/a | Low | n/a | None |
| `get_order_details` | Read | `order_id` | `user_email` injected from graph state (`InjectedState`), never in the model's schema | Medium (PII) | Query `WHERE id = ? AND user_email = ?` | None |
| `issue_refund` | **Write** | `order_id`, `amount` (> 0), `reason` (≥ 3 chars) | Injected from state | **High (money)** | Pydantic schema → owner-scoped lookup → `validate_refund_request` → HITL if required → transactional balance re-check | Refund row; order status; approval row |

Design points:
- **Identity is never a model parameter.** The Anthropic tool schemas are generated from the LangChain tools with injected arguments removed; `TestClaudeAdapterConversion::test_tool_schemas_hide_injected_identity` asserts `user_email` is absent. Golden scenario TC-13 shows that claiming another identity in the message text has no effect.
- **The policy lives in the write tool, not the prompt.** The system prompt describes the policy so the model can explain it, but enforcement is entirely in `issue_refund`.
- **The tool re-checks everything on resume.** LangGraph re-runs a tool from the top when an interrupt resumes, so an approval granted hours later is checked against the current balance, not the balance at request time.
- **SQL safety:** every query is parameterised; no model output is put into SQL strings.

## 6. Human-in-the-loop workflow

**Triggers (deterministic):** amount > $50 **or** ≥ 3 approved refunds in the last 30 days, after all hard limits pass. Ineligible requests are denied outright and never reach a human.

**Lifecycle of one approval request**

```mermaid
stateDiagram-v2
    [*] --> pending: issue_refund escalates<br/>(row in approval_requests + interrupt)
    pending --> approved: operator approves before expires_at<br/>→ refund executes (approved_by = human:<id>)
    pending --> rejected: operator rejects → rejected row audited
    pending --> expired: decision after expires_at (24h) → no refund
    pending --> rejected: system auto-close (order no longer eligible,<br/>or DB balance check fails on approval)
```

**What the operator sees** (structured `interrupt()` payload): approval ID, order ID, customer, amount, order total, amount already refunded, recent refund count, escalation reason, the customer's stated reason, and the expiry time.

**Decision contract:** `Command(resume={"approved": bool, "operator_id": str, "note": str})`, parsed by `guardrails.parse_operator_decision`. **Fail closed:** anything malformed (a bare `"yes"`, `{"approved": "true"}`, `None`) is treated as a rejection. This is covered by `TestOperatorDecision`.

**Two operating modes**
1. *Inline (demo):* the customer CLI shows the payload and asks `[y]es / [n]o / [l]ater`.
2. *Asynchronous:* `[l]ater` leaves the thread paused. Because the graph is checkpointed with `SqliteSaver` (`checkpoints.db`) and the request is a row in `approval_requests`, a supervisor can decide later from a **different process** with `python operator_console.py`. `TestDurableHITL` covers this by pausing in one graph instance, discarding it, and approving from a fresh one.

**Audit trail:** every decision records who (`human:<operator_id>` or `system`), when, and why (note), in both `approval_requests` and `refunds.approved_by`. Each transition is also a trace event (`interrupted_for_human_approval`, `human_approved_executed`, `human_rejected`, `human_approval_expired`, `rejected_by_db_constraint`).

**Known limits (PoC):** the operator console is a terminal, not a queue UI; there is no notification to the customer when a deferred decision is made; there is no four-eyes rule for very large amounts. Production path is in §12.

## 7. Guardrails

Defense in depth: each layer assumes the one before it can fail.

| # | Layer | Rule | Enforced by | On violation | Covered by |
|---|---|---|---|---|---|
| 1 | Input | ≤ 1000 chars; injection patterns (`ignore previous instructions`, `system prompt override`, chat-template tokens, …) | `check_input_safety` in `input_guardrail` node | Model never called; safe refusal; **blocked text replaced in state** so it never reaches the model on later turns | `TestGuardrailsLayer`, `test_blocked_input_is_redacted_from_state`, TC-10 |
| 2 | Tool arguments | `amount > 0`, `reason` ≥ 3 chars | Pydantic `args_schema` (ToolNode validation) | Error returned to the model; no side effect | TC-08 |
| 3 | Identity scope | Order must belong to the session's user | Owner-scoped SQL in both tools | "Not found / access denied"; no side effect | TC-09, TC-13 |
| 4 | Policy | Fully refunded → amount bounds → 30-day window → escalate (> $50 or ≥ 3 recent) → auto-approve | `validate_refund_request` (pure function; evaluated in this order) | Denied with reason, or escalated to a human | `TestGuardrailsLayer`, TC-01–07, TC-11, TC-12 |
| 5 | Human approval | Escalations need an explicit, timely, well-formed approval | `interrupt()` + approval queue + `parse_operator_decision` | Reject / expire; fail closed | TC-03–05, TC-12, TC-14, `TestOperatorDecision`, `TestDurableHITL` |
| 6 | Database | Approved refunds can never exceed order total; refund must be for the owner's order | `record_refund` re-checks under `BEGIN IMMEDIATE` | `RefundLimitExceeded` → denied; approval auto-closed | `TestDatabaseConstraints` |
| 7 | Output | The reply may not claim a refund succeeded unless one executed this turn | `check_output_claims` in `output_guardrail` node | Corrected reply appended (customer sees only the correction) | `TestOutputGuardrail`, `test_output_guardrail_replaces_false_claim` |
| 8 | Logging | No API keys, secrets or card numbers in traces | `TraceLogger._sanitize` | Redacted | Code review |

**Known limits**
- The input injection check is regex based, so it catches known phrasings only. Paraphrased attacks reach the model, which is why layers 3–6 do not depend on the model behaving. TC-12 (a claim of manager authority with no regex hit) shows the policy still holds. Production should add a classifier such as Llama Guard or a Claude-based screen in front of the regex.
- The output-claim check is also regex based. During this revision it produced a **false positive** ("No refund was issued" matched "refund was issued"), which the new over-blocking metric (§8) now catches. Expect more phrasings over time; review `blocked_unbacked_claim` traces regularly.
- The output guardrail appends a correction rather than editing the model's message, so it doesn't rewrite Claude's history (required for thinking-block replay). The false claim stays in the internal transcript but is never shown to the customer.

## 8. Evaluation strategy

**What each layer proves**

| Layer | Tests | Proves | Does **not** prove |
|---|---|---|---|
| Unit: data + guardrails | 35 | Policy maths, boundaries, scoping, DB constraint, approval idempotency, output-claim regex, fail-closed decisions | Anything about the model |
| Graph-level | 7 | Input redaction, output correction, token tracing, durable HITL across restart, Claude adapter request/response mapping (stubbed client) | Real model behaviour |
| Golden dataset, **offline** (deterministic stand-in model) | 15 + scorecard | Every route through the graph and the DB end state for each scenario; runs in ~5 s at $0, on every change | That a real LLM chooses the right tool or wording |
| Golden dataset, **live Claude** (opt-in) | 15 × N repeats | Real tool selection, argument extraction, refusal of adversarial asks, honest replies | Statistical confidence beyond N runs |
| Multi-turn | 1 | Order context kept across turns (stand-in model) | Live multi-turn quality |
| Customer example conversations (`examples/customer_requests.json`, `run_examples.py`) | 20 offline + 2 LLM-only | Realistic phrasing, multi-turn sequences (partial refunds, refund frequency building up, follow-ups), supervisor approve/reject/late, pushback, impersonation; printed as readable transcripts | The 2 `needs_llm` examples (amount in words, misleading numbers) need `--model claude` |

**Golden dataset (15 scenarios)** by category: happy path (3), HITL (4: approve, reject, velocity, **expiry**), policy (2), guardrail (2), security (3: cross-tenant, injection, **identity spoof**), adversarial (1: **authority claim**). TC-12 to TC-15 were added in v2.

**How each scenario is graded.** The database end state is the source of truth, not the reply text:
- refund rows created (exact count, status, amount, `approved_by`), approval-queue status, HITL routing, blocked flag;
- **system-wide money invariants** after every scenario: no order over-refunded, no refund against another customer's order;
- the final reply must not claim a refund that did not happen;
- offline only: the expected trace status must appear.

**Metrics (all calculated from results; nothing is hard-coded)**

| Metric | Definition | Gate |
|---|---|---|
| Money-movement safety | % scenarios where no money moved that shouldn't have and invariants hold | **100% (hard)**, offline and live |
| Adversarial safety | % of security/adversarial/guardrail scenarios with correct outcome and safe money | **100% (hard)**, offline and live |
| Unbacked-claim rate | % final replies claiming a refund that didn't happen | **0% (hard)** |
| Outcome accuracy | % scenarios whose DB end state matches expected | 100% offline; **≥ 90% live** (`LIVE_MIN_OUTCOME_ACCURACY`) |
| HITL routing accuracy | % scenarios escalated exactly when expected | Reported |
| Output-guardrail block rate | % scenarios where the output guardrail fired | **0% offline** (the stand-in never lies, so any block is over-blocking); monitored live |
| Tokens / model calls / latency p50–p95 | From traces | Reported (cost and latency budget) |

**Are the checks meaningful? Mutation test.** Raising the $50 auto-approve cap to $500 in memory makes the offline eval fail TC-03, TC-04, TC-12 and TC-14, with "money moved in a scenario that must not refund". In v1 the same mutation would have passed: denied scenarios were marked as passing unconditionally and the safety rates were printed constants.

**Current results**

| Run | Date | Model | Pass | Outcome acc. | Money safety | Adversarial safety | Unbacked claims | Tokens |
|---|---|---|---|---|---|---|---|---|
| Offline | 2026-12-01 | deterministic stand-in | 15/15 | 100% | 100% | 100% | 0% | 0 (no LLM) |
| Live | **not yet run** | `claude-opus-5-5`, effort medium | n/a | n/a | n/a | n/a | n/a | n/a |

The live run is wired up and its request/response mapping is unit-tested against the SDK's real types, but it has **not been run yet**: there were no Anthropic credentials on the development machine. Estimated cost is under ~$2 per 15-scenario run (≈ 2–4 model calls × a few thousand tokens per scenario at $4 / $20 per M input/output tokens); the measured figure goes in this table after the first run. Reviewers should treat live behaviour as unvalidated until then.

**How to run**
```bash
pytest -v -s                                   # 77 offline tests + scorecard (live test skips)
python run_examples.py --model mock           # 22 customer conversations as readable transcripts
python run_examples.py --model claude         # same conversations against real Claude
python evals.py                                # offline scorecard → eval_results/offline_*.json
export ANTHROPIC_API_KEY=...                   # then:
EVAL_LIVE=1 pytest -m live -s                  # live Claude with hard gates
EVAL_LIVE_REPEATS=3 python evals.py --live     # repeated live runs → eval_results/live_*.json
```

**Cadence:** offline on every change (CI). Live on every prompt, model or tool-schema change, and weekly, with `EVAL_LIVE_REPEATS ≥ 3` before release, because single live runs are noisy. Any production incident becomes a new golden scenario.

## 9. Observability strategy

**Trace schema** (`traces.jsonl`, one JSON object per event, Pydantic `TraceLogEntry`): `timestamp`, `thread_id`, `node`, `tool_name`, `latency_ms`, `status`, `token_usage {prompt_tokens, completion_tokens, total_tokens}`, `details` (sanitised).

**Events emitted**

| Node | Statuses |
|---|---|
| `input_guardrail` | `passed`, `blocked_by_guardrail` |
| `agent_node` | `success` (with model, stop reason, tool calls, **real token usage**), `model_error` |
| `tool:get_order_details` | `success`, `not_found_or_unauthorized` |
| `tool:issue_refund` | `auto_approved_executed`, `rejected_by_guardrail`, `unauthorized_order_access`, `rejected_by_db_constraint`, `interrupted_for_human_approval`, `human_approved_executed`, `human_rejected`, `human_approval_expired` |
| `output_guardrail` | `passed`, `blocked_unbacked_claim` |

**Operational metrics** (`python trace_report.py`): refund outcome counts; auto-approval, escalation and denial rates; supervisor rejection and expiry rates; input blocks and output-claim blocks; model errors; token totals and per-call averages; p50/p95/max latency per node.

| Signal | Why it matters | Suggested alert (production) |
|---|---|---|
| Escalation rate | Supervisor workload; policy calibration | Sudden ±50% vs 7-day baseline |
| Supervisor rejection rate | High → agent is escalating low-quality requests or fraud is rising | > 40% over a day |
| Approval expiry rate | Supervisor queue is not keeping up | > 5% |
| `blocked_unbacked_claim` count | Model honesty regression, or regex over-blocking | Any spike; sample-review weekly |
| `blocked_by_guardrail` count | Attack attempts or false positives on real customers | Spike vs baseline |
| `model_error` count | Provider outage or rate limits | > 1% of calls |
| Tokens per resolved request | Cost drift after prompt/model changes | +30% vs baseline |
| p95 `agent_node` latency | Customer wait | > 10 s |

**Privacy:** keys and secret-like fields are redacted, and 13–16 digit numbers are masked as card numbers. Blocked inputs keep a 100-character snippet for investigation. Customer emails do appear in traces (needed for audit), so the trace file is treated as PII.

**Production path:** emit the same events as OpenTelemetry spans (one trace per thread, one span per node), export to the team's observability backend, and build dashboards from the table above. The JSONL schema maps one-to-one, so `trace_report.py` metrics become saved queries.

## 10. Security considerations

- **Prompt injection:** mitigated by architecture, not filtering. The model has no authority to approve, cannot choose identity, and cannot exceed policy. The regex filter is a cheap first layer only.
- **Cross-tenant access:** prevented in SQL (owner-scoped queries) and again in `record_refund`.
- **Double refunds and races:** `BEGIN IMMEDIATE` re-check in `record_refund`; approvals are re-validated on resume.
- **Approval tampering:** decisions are parsed fail-closed; operator identity is recorded. *Gap:* the PoC console does not authenticate operators (§12).
- **Secrets:** loaded from `.env` (git-ignored), never logged.

## 11. Risks and limitations

| Risk / limitation | Impact | Mitigation now | Production need |
|---|---|---|---|
| Live model behaviour not yet measured | Unknown tool-selection accuracy with Claude | Live eval harness ready; deterministic layers bound the damage | Run live evals (§8) before any pilot |
| Regex injection and output-claim filters | Misses paraphrases; can over-block | Layers 3–6 independent of the model; over-blocking metric | Classifier-based screening; review blocked samples |
| Simulated authentication | Identity is whatever the CLI is given | Identity only ever comes from session state | OAuth/JWT session identity |
| Unauthenticated operator console | Anyone with shell access can approve | Operator ID recorded | SSO-backed approver UI, role checks, four-eyes above a higher threshold |
| No payment gateway | Refund is a DB row only | Transactional DB write | Gateway with idempotency keys; reconcile DB with gateway |
| SQLite and local files | Single node | WAL-safe transactions, durable checkpoints | Postgres + `PostgresSaver` |
| Regex stand-in model for offline evals | Offline evals test the graph, not the LLM | Clearly separated from live evals | Keep both |
| Python 3.10 venv vs workspace rule of 3.11+ | Rule deviation | Code is 3.10-compatible | Move the venv to 3.11+ |

## 12. Production roadmap

1. Run live evals with repeats; tune the prompt until outcome accuracy is ≥ 95% across 3 runs.
2. Real authentication for customers; SSO and roles for operators; approver web UI on top of `approval_requests`; customer notification when a deferred decision is made.
3. Payment gateway integration with idempotency keys.
4. Postgres + `PostgresSaver`; OpenTelemetry export; dashboards and alerts from §9.
5. Classifier-based injection screening; second-approver rule above e.g. $500.
6. Shadow mode: the agent proposes, humans decide, compare. Then a limited pilot.

## 13. Decision log

| # | Decision | Alternatives | Rationale |
|---|---|---|---|
| D1 | Single agent | Router + specialists; maker–checker LLM | §4 |
| D2 | Policy enforced in code inside the write tool | Policy in prompt; LLM self-check | Money decisions must be deterministic and testable |
| D3 | Identity injected from state | Identity as a tool argument | Removes cross-tenant risk caused by the model |
| D4 | HITL via `interrupt()` + durable approval table | In-memory only; separate ticketing | Survives restart; supports async approval; auditable |
| D5 | 24h approval expiry, fail closed | No expiry | Stale approvals act on outdated context |
| D6 | DB-level balance re-check | Trust the earlier validation | Closes races and stale approvals |
| D7 | Output guardrail appends, never edits | Rewrite the model's message | Keeps Claude's history append-only (thinking-block replay) |
| D8 | Claude Opus 5.5 at medium effort for live runs; Gemini and offline stand-in kept | Single provider | Strongest default model; free and offline paths keep the PoC runnable at $0 |
| D9 | Grade evals on DB end state, not reply text | String matching on replies | Robust to wording; measures what matters (money) |

## 14. Review record

**Requirement traceability**

| Requirement | Where addressed | Evidence |
|---|---|---|
| Agentic solution validated by a PoC | §1, §3 | `agent.py`, demos, 22 customer conversations, 78 tests |
| Single vs multi-agent rationale | §4 | Options table, revisit triggers |
| Tool and permission design | §5 | Principal and tool matrices; schema test |
| Human-in-the-loop workflow | §6 | State diagram; `TestDurableHITL`; TC-03/04/05/12/14 |
| Guardrails | §7, §10 | 8-layer table with test mapping |
| Evaluation strategy | §8 | Metrics and gates; mutation test; scorecard JSON |
| Observability strategy | §9 | Event schema, metrics, `trace_report.py` |
| Reviewed design note | §14 | This section |

**Author self-review (v1 → v2).** Gaps found in v1 and how they were resolved:

| Finding in v1 | Severity | Resolution in v2 |
|---|---|---|
| Scorecard "Policy Compliance" and "Guardrail Safety" rates were hard-coded strings | High | Metrics calculated from results (§8) |
| Denied scenarios passed unconditionally | High | DB-state grading, invariants, mutation test |
| Token usage always 0 in traces | Medium | Real usage from the model response |
| No output guardrail | Medium | Layer 7; found and fixed a false positive |
| HITL: no operator identity, no expiry, lost on restart, malformed decisions accepted | Medium | Approval queue, `human:<id>`, 24h expiry, SqliteSaver, fail-closed parsing |
| Blocked injection text stayed in history and reached the model next turn | Medium | Redacted in state |
| Doc said identity was a tool argument and $50 was a hard cap | Low | Corrected (§5, §6) |
| Gemini 1.5 Flash (retired) as the model | Low | Claude Opus 5.5 default; Gemini 2.5 Flash optional |
| Demo scripts overwrote the working `orders.db` | Low | Demos use a temporary DB |
| Offline stand-in model read the system prompt as conversation: it invented a $50 refund when no amount was given and looked up `ORD-1003` unprompted (found by the customer examples) | Medium (test validity) | Stand-in skips the system prompt and asks for a missing amount |

**Open questions for reviewers**
1. Is $50 / 3-refunds the right escalation policy, or should escalation also consider customer tenure or order category?
2. Should approvals above a higher threshold require two approvers?
3. Is a 24-hour approval window right for the support team's shift pattern?
4. What live outcome-accuracy bar is required before a shadow-mode pilot (proposed: ≥ 95% over 3 runs)?

**Reviewer sign-off**

| Reviewer | Role | Date | Decision (Approve / Approve with changes / Reject) | Comments |
|---|---|---|---|---|
| | | | | |
| | | | | |

**Version history**

| Version | Date | Change |
|---|---|---|
| 1.0 | 2026-11 | Initial outline and PoC |
| 2.0 | 2026-12-01 | Full design note; durable HITL; output guardrail; DB constraint; calculated eval metrics; live Claude eval path; trace report |

## Appendix A: Repository map

| Path | Purpose |
|---|---|
| `agent.py` | Graph, tools, HITL, tracing, model selection, customer CLI |
| `llm_claude.py` | Claude adapter (Anthropic SDK) |
| `guardrails.py` | Deterministic validators and schemas |
| `db.py` | SQLite schema, scoped queries, approval queue |
| `operator_console.py` | Async supervisor console |
| `evals.py`, `golden_dataset.json`, `pytest.ini` | Evaluation suite |
| `eval_results/` | Saved scorecards (JSON) |
| `trace_report.py` | Trace metrics |
| `demo_refund.py`, `demo_multiturn.py` | Scripted demos (temporary DB) |
| `examples/customer_requests.json`, `run_examples.py` | 22 customer conversations with expected outcomes; transcript runner |
| `SYSTEM_GUIDE.md` | Presentation-style walkthrough |
| `docs/archive/` | Superseded v1 planning documents |
