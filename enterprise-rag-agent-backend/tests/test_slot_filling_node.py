# -*- coding: utf-8 -*-
"""S3：补槽唯一在 Planner（apply_slot_filling_to_route）。"""
import pytest

from services.intent import classify_intent, apply_confidence_routing
from services.planning import (
    intent_result_to_understanding_state,
    apply_slot_filling_to_route,
    route_from_intent,
    plan_route_and_action,
)
from services.langgraph_agent.nodes.slot_filling import slot_filling_node
from services.langgraph_agent.nodes.planner import planner_node
from services.langgraph_agent.state import create_initial_state
from services.langgraph_agent.conversation_phase import ConversationPhase


@pytest.mark.gate
def test_apply_slot_filling_only_on_route():
    q = "帮我请 3 天年假，从下周一"
    r = classify_intent(q)
    r2, meta = apply_confidence_routing(r, q)
    route = route_from_intent(r2, meta, query=q, record_trace=False)
    assert route.get("slot_fill_applied") is not True
    filled = apply_slot_filling_to_route(route)
    assert filled.get("slot_fill_applied") is True
    assert filled.get("intent") == "submit_leave_approval"


@pytest.mark.gate
def test_slot_filling_node_does_not_mutate_slots():
    q = "帮我请 3 天年假，从下周一"
    r = classify_intent(q)
    r2, meta = apply_confidence_routing(r, q)
    state = create_initial_state(q, "slot-fill-test")
    state.update(intent_result_to_understanding_state(r2, meta))
    before_params = dict(state.get("params") or {})
    before_missing = list(state.get("missing_fields") or [])

    slot_out = slot_filling_node(state)
    assert slot_out.get("conversation_phase") == ConversationPhase.SLOT_FILLING.value
    assert slot_out.get("intent") is None
    assert slot_out.get("slot_fill_applied") is False
    assert slot_out.get("params", before_params) == before_params or "params" not in slot_out
    state.update(slot_out)
    assert dict(state.get("params") or {}) == before_params
    assert list(state.get("missing_fields") or []) == before_missing


@pytest.mark.gate
def test_planner_fills_slots_and_sets_action():
    q = "帮我请 3 天年假，从下周一"
    r = classify_intent(q)
    r2, meta = apply_confidence_routing(r, q)
    state = create_initial_state(q, "slot-fill-test")
    state.update(intent_result_to_understanding_state(r2, meta))
    state.update(slot_filling_node(state))

    plan = planner_node(state)
    assert plan.get("conversation_phase") == ConversationPhase.PLANNING.value
    assert plan.get("intent") == "submit_leave_approval"
    assert plan.get("slot_fill_applied") is True
    assert plan.get("action") == "ASK_USER"


@pytest.mark.gate
def test_plan_route_and_action_matches_plan_from_intent():
    q = "张三的工资是多少"
    r = classify_intent(q)
    r2, meta = apply_confidence_routing(r, q)
    a = plan_route_and_action(r2, meta, query=q, record_trace=False)
    from services.planning import plan_from_intent

    b = plan_from_intent(r2, meta, query=q, record_trace=False)
    assert a.get("action") == b.get("action")
    assert a.get("intent") == b.get("intent")
