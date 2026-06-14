# -*- coding: utf-8 -*-
"""P2 模糊句 → LOW 置信度 → ASK_USER。"""
import pytest

from services.intent import classify_intent, QueryType
from services.intent.confidence_routing import apply_confidence_routing
from services.langgraph_agent.state import Action


def _resolve(query: str, history=None):
    from services.planning import plan_from_intent

    r = classify_intent(query, history=history or [])
    r2, meta = apply_confidence_routing(r, query, history=history or [])
    plan = plan_from_intent(r2, meta, query=query, record_trace=False)
    route = {k: plan.get(k) for k in ("intent", "params", "missing_fields", "action", "thought")}
    return r2, meta, plan, route


def test_ambiguous_leave_clarify():
    r2, meta, plan, route = _resolve("我想请假")
    assert r2.query_type == QueryType.LOW_CONFIDENCE
    assert meta.get("confidence_resolved_by") == "rules:clarify"
    assert plan.get("action") == Action.ASK_USER.value
    assert route["intent"] != "SEARCH"


@pytest.mark.parametrize(
    "query,exp_type,exp_resolved,exp_action,route_intent",
    [
        ("想请假", QueryType.LOW_CONFIDENCE, "rules:clarify", Action.ASK_USER.value, "LOW_CONFIDENCE"),
        ("帮我查一下", QueryType.LOW_CONFIDENCE, "rules:clarify", Action.ASK_USER.value, "LOW_CONFIDENCE"),
        ("我要请假", QueryType.LOW_CONFIDENCE, "rules:clarify", Action.ASK_USER.value, "LOW_CONFIDENCE"),
        ("我想请假，需要什么流程", QueryType.RAG_QUERY, "rules", None, "SEARCH"),
        ("帮我请假", QueryType.TOOL_ACTION, "rules", Action.ASK_USER.value, "submit_leave_approval"),
    ],
)
def test_ambiguous_and_clear_cases(query, exp_type, exp_resolved, exp_action, route_intent):
    r2, meta, plan, route = _resolve(query)
    assert r2.query_type == exp_type
    if exp_resolved == "rules":
        assert meta.get("confidence_resolved_by") == "rules"
    else:
        assert exp_resolved in meta.get("confidence_resolved_by", "")
    if exp_action:
        assert plan.get("action") == exp_action
    else:
        assert plan.get("action") in (None, "CALL_TOOL", "SEARCH")
    assert route.get("intent") == route_intent
