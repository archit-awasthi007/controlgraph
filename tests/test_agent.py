from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from controlgraph.eval.benchmark import retrieval_metrics


def _ask(app, q, thread="t"):
    return app.invoke({"messages": [HumanMessage(q)]}, {"configurable": {"thread_id": thread}})


def test_clarify_then_resolve(svc):
    app = svc.agent(checkpointer=InMemorySaver())
    out = _ask(app, "What does F0007 mean?", "c1")
    assert "Which drive" in out["answer"]
    out = _ask(app, "XD-700", "c1")
    assert "Encoder signal loss" in out["answer"]
    assert "Braking resistor" not in out["answer"]


def test_follow_up_uses_memory_and_skips_tried_actions(svc):
    app = svc.agent(checkpointer=InMemorySaver())
    _ask(app, "My XD-200 trips with F0002 when the conveyor stops", "c2")
    out = _ask(app, "I already increased the deceleration time but it still trips. What next?", "c2")
    assert "XD-200:F0002" in out["active_faults"]
    assert "already tried" in out["answer"]
    assert out["citations"], "answers must carry chunk citations"


def test_history_is_summarized_under_budget(svc):
    svc.settings.history_token_budget = 300
    try:
        app = svc.agent(checkpointer=InMemorySaver())
        for q in ["XD-200 F0001", "XD-200 F0004", "XD-200 F0005", "XD-200 F0006"]:
            _ask(app, q, "c3")
        st = app.get_state({"configurable": {"thread_id": "c3"}}).values
        assert st["summary"].startswith("Earlier questions:")
        assert len(st["messages"]) <= 6
    finally:
        svc.settings.history_token_budget = 1200


def test_retrieval_metrics():
    item = {"evidence": [{"family": "XD-200", "contains": "F0001 Overcurrent"}, {"family": "XD-200", "contains": "PR-03"}]}
    r = {"facts": [], "chunks": [{"family": "XD-700", "text": "F0001 Overcurrent"},
                                 {"family": "XD-200", "text": "F0001 Overcurrent ..."}]}
    m = retrieval_metrics(item, r)
    assert m["evidence_recall"] == 0.5 and m["complete"] == 0.0 and m["mrr"] == 0.5
