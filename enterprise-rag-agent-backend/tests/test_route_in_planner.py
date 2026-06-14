# -*- coding: utf-8 -*-
"""Phase 5：route_map 仅经 Planner 进入图状态。"""
import pytest

from services.intent import classify_intent, apply_confidence_routing
from services.planning import intent_result_to_understanding_state
from services.langgraph_agent.nodes.slot_filling import slot_filling_node
from services.langgraph_agent.state import create_initial_state


@pytest.mark.gate
def test_slot_filling_does_not_set_route_intent():
    q = "李四在哪个部门？考勤怎么样"
    r = classify_intent(q)
    r2, meta = apply_confidence_routing(r, q)
    state = create_initial_state(q, "route-planner-test")
    state.update(intent_result_to_understanding_state(r2, meta))
    out = slot_filling_node(state)
    assert out.get("intent") is None
    assert out.get("execution_mode") in ("", None)
    assert not out.get("sub_tasks")
