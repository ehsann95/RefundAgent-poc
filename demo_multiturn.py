"""Demo: multi-turn conversational context retention."""

import tempfile
from pathlib import Path

# Demos use a throwaway database so they never overwrite your working orders.db.
_DEMO_DIR = Path(tempfile.mkdtemp(prefix="refund-demo-"))
DEMO_DB = str(_DEMO_DIR / "demo_orders.db")
DEMO_TRACES = str(_DEMO_DIR / "demo_traces.jsonl")

import db
import agent
from langchain_core.messages import HumanMessage, AIMessage

def run_multiturn_demo():
    db.seed_db(DEMO_DB)
    app = agent.build_refund_agent(db_path=DEMO_DB, trace_file=DEMO_TRACES)

    thread_id = "test-multiturn-thread"
    config = {"configurable": {"thread_id": thread_id}}
    user_email = "alice@example.com"

    print("=" * 70)
    print("TEST: Multi-Turn Conversation with Context Retention")
    print("=" * 70)

    # Turn 1
    t1 = "I want to refund for my order ORD-1003 for $60.00"
    print(f"Customer > {t1}")
    app.invoke({
        "messages": [HumanMessage(content=t1)],
        "user_email": user_email,
        "thread_id": thread_id,
        "is_blocked": False
    }, config=config)

    s1 = app.get_state(config)
    ai1 = next(m for m in reversed(s1.values["messages"]) if isinstance(m, AIMessage))
    print(f"Agent    > {ai1.content}\n")

    # Turn 2: Customer clarifies amount without re-stating the order ID
    t2 = "it ws $45.00"
    print(f"Customer > {t2}")
    app.invoke({
        "messages": [HumanMessage(content=t2)],
        "user_email": user_email,
        "thread_id": thread_id,
        "is_blocked": False
    }, config=config)

    s2 = app.get_state(config)
    ai2 = next(m for m in reversed(s2.values["messages"]) if isinstance(m, AIMessage))
    print(f"Agent    > {ai2.content}\n")

    # Turn 3: Customer looks up another order
    t3 = "Can you check my order ORD-1001?"
    print(f"Customer > {t3}")
    app.invoke({
        "messages": [HumanMessage(content=t3)],
        "user_email": user_email,
        "thread_id": thread_id,
        "is_blocked": False
    }, config=config)

    s3 = app.get_state(config)
    ai3 = next(m for m in reversed(s3.values["messages"]) if isinstance(m, AIMessage))
    print(f"Agent    > {ai3.content}\n")

    # Turn 4: Customer confirms refund without re-stating the order ID
    t4 = "please refund it for $35.00"
    print(f"Customer > {t4}")
    app.invoke({
        "messages": [HumanMessage(content=t4)],
        "user_email": user_email,
        "thread_id": thread_id,
        "is_blocked": False
    }, config=config)

    s4 = app.get_state(config)
    ai4 = next(m for m in reversed(s4.values["messages"]) if isinstance(m, AIMessage))
    print(f"Agent    > {ai4.content}\n")

    print("=" * 70)

if __name__ == "__main__":
    run_multiturn_demo()
