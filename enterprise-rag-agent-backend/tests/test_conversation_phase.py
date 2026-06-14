# -*- coding: utf-8 -*-
"""ConversationPhase 运行时 FSM（Phase 1 可观测）。"""
import pytest

from services.langgraph_agent.conversation_phase import ConversationPhase, with_phase
from services.langgraph_agent.nodes.planner import planner_node
from services.langgraph_agent.state import create_initial_state
from services.intent import classify_intent, apply_confidence_routing
from services.planning import intent_result_to_understanding_state


@pytest.mark.gate
def test_with_phase_sets_field():
    out = with_phase(ConversationPhase.PLANNING, {"action": "SEARCH"})
    assert out["conversation_phase"] == "PLANNING"
    assert out["action"] == "SEARCH"


@pytest.mark.gate
def test_initial_state_idle():
    st = create_initial_state("你好", "phase-test")
    assert st["conversation_phase"] == ConversationPhase.IDLE.value


@pytest.mark.gate
def test_planner_node_sets_planning_phase():
    q = "年假有几天"
    r = classify_intent(q)
    r2, meta = apply_confidence_routing(r, q)
    state = create_initial_state(q, "phase-planner")
    state.update(intent_result_to_understanding_state(r2, meta))
    plan = planner_node(state)
    assert plan.get("conversation_phase") == ConversationPhase.PLANNING.value
    assert plan.get("action") in ("SEARCH", "CALL_TOOL", "ASK_USER")
