# -*- coding: utf-8 -*-
"""Phase 2：IntentUnderstanding 契约与理解层序列化。"""
import pytest

from services.intent import classify_intent, apply_confidence_routing
from services.planning import (
    intent_result_to_understanding_state,
    understanding_to_intent_result,
    map_intent_to_route,
)


@pytest.mark.gate
def test_intent_understanding_roundtrip():
    q = "张三的工资是多少"
    r = classify_intent(q)
    r2, meta = apply_confidence_routing(r, q)
    u = r2.to_understanding(meta)
    assert u.primary_intent == "query_salary"
    assert u.slots.get("name") == "张三"
    assert u.hints.get("query_type") == "tool_query"
    restored = u.to_intent_result()
    assert restored.primary_intent == r2.primary_intent
    assert restored.slots == r2.slots


@pytest.mark.gate
def test_understanding_state_has_no_route_fields():
    q = "帮我请 3 天年假，从下周一"
    r = classify_intent(q)
    r2, meta = apply_confidence_routing(r, q)
    patch = intent_result_to_understanding_state(r2, meta)
    assert patch.get("intent") is None
    assert patch.get("action") is None
    assert patch.get("sub_tasks") == []
    u = patch["understanding"]
    assert u["primary_intent"] == "submit_leave_approval"
    assert "employee_name" in u["missing"]
    assert "classified_sub_tasks" in u["hints"]
    assert "conf_meta" in patch["plan_context"]
    assert "classified_sub_tasks" not in patch["plan_context"]


@pytest.mark.gate
def test_understanding_to_intent_result_from_state():
    q = "张三的工资是多少"
    r = classify_intent(q)
    r2, meta = apply_confidence_routing(r, q)
    state = intent_result_to_understanding_state(r2, meta)
    back = understanding_to_intent_result(state)
    assert back.primary_intent == r2.primary_intent


@pytest.mark.gate
def test_map_intent_to_route_via_planning_only():
    q = "张三的工资是多少"
    r = classify_intent(q)
    route = map_intent_to_route(r)
    assert route["intent"] == "query_salary"


@pytest.mark.gate
def test_route_from_intent_not_in_public_intent_init():
    import services.intent as intent_pkg

    assert "map_intent_to_route" not in intent_pkg.__all__
    assert "route_from_intent" not in intent_pkg.__all__
