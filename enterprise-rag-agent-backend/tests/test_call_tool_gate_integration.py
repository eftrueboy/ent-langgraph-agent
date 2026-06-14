# -*- coding: utf-8 -*-
"""call_tool 第二层闸门 + intent → planner → call_tool 集成（防回归）。"""
from __future__ import annotations

import uuid

import pytest

from tools.db_init import init_database
from services.intent import classify_intent
from services.dialogue_manager import dm_enter
from services.memory_service import (
    init_memory_backend,
    clear_pending_intent,
    get_pending_intent,
    update_history,
    clear_history,
)
from services.langgraph_agent.nodes.intent_classifier import intent_classifier_node
from services.langgraph_agent.nodes.planner import planner_node
from services.langgraph_agent.nodes.call_tool import call_tool_node
from services.planning import map_intent_to_route
from services.langgraph_agent.state import create_initial_state, Action


@pytest.fixture(scope="module", autouse=True)
def _db():
    init_database()


@pytest.fixture
def gate_session():
    init_memory_backend()
    session_id = f"gate-{uuid.uuid4().hex[:8]}"
    clear_history(session_id)
    clear_pending_intent(session_id)
    yield session_id
    clear_history(session_id)
    clear_pending_intent(session_id)


@pytest.mark.gate
def test_call_tool_blocks_unscoped_reimburse_bypass(gate_session: str):
    """planner 若误放行，call_tool 入口闸门仍应拒绝无语境写操作。"""
    state = create_initial_state("顺便帮提交", gate_session)
    state.update(
        {
            "intent": "submit_reimbursement",
            "params": {},
            "missing_fields": [],
            "action": Action.CALL_TOOL.value,
        }
    )
    out = call_tool_node(state)
    assert out.get("action") == Action.ASK_USER.value
    assert out.get("thought")


@pytest.mark.gate
def test_intent_planner_stops_before_call_tool_when_missing_name(gate_session: str):
    """首轮缺姓名：intent → planner 应 ASK_USER，不进入 call_tool。"""
    query = "我想报销，帮我提交一下"
    state = create_initial_state(query, gate_session)
    ic = intent_classifier_node(state)
    state.update(ic)
    plan = planner_node(state)
    assert plan.get("action") == Action.ASK_USER.value
    assert get_pending_intent(gate_session) is not None
    assert get_pending_intent(gate_session).get("intent") == "submit_reimbursement"


@pytest.mark.gate
def test_intent_planner_call_tool_executes_reimburse_when_ready(gate_session: str):
    """槽位齐 + pending anchor：intent → planner → call_tool 应直出并清 pending（G1）。"""
    session_id = gate_session
    dm_enter(
        session_id,
        "submit_reimbursement",
        {
            "employee_name": "赵六",
            "name": "赵六",
            "_anchor_query": "我想报销，帮我提交一下",
        },
        ["expense_type", "amount"],
        ttl_seconds=600,
        reason="test_setup",
    )
    history = [
        {"role": "user", "content": "我想报销，帮我提交一下"},
        {"role": "assistant", "content": "请问您是谁？请告诉我您的姓名（例如：我是张三）。"},
        {"role": "user", "content": "赵六"},
        {"role": "assistant", "content": "请问本次报销的费用类型是什么？"},
    ]
    for msg in history:
        update_history(session_id, msg["role"], msg["content"])

    query = "差旅费，500元"
    state = create_initial_state(query, session_id)
    state["history"] = history

    ic = intent_classifier_node(state)
    state.update(ic)
    plan = planner_node(state)
    assert plan.get("intent") == "submit_reimbursement"
    assert plan.get("missing_fields") == []

    assert plan.get("action") == Action.CALL_TOOL.value
    state.update(plan)

    out = call_tool_node(state)
    assert out.get("action") != Action.ASK_USER.value
    answer = out.get("full_answer") or ""
    assert "赵六" in answer
    assert get_pending_intent(session_id) is None


@pytest.mark.gate
def test_classifier_route_then_call_tool_guard_consistency(gate_session: str):
    """classifier 闸门与 call_tool 入口闸门对同一 route 结论一致。"""
    from services.intent.tool_route_guard import check_tool_execution_allowed

    pending = {
        "intent": "submit_reimbursement",
        "params": {"_anchor_query": "我想报销，帮我提交一下"},
        "missing_fields": ["employee_name"],
    }
    history = [
        {"role": "user", "content": "我想报销，帮我提交一下"},
        {"role": "assistant", "content": "请问您是谁？"},
    ]
    result = classify_intent("赵六", history=history, pending=pending, known_names=["赵六"])
    route = map_intent_to_route(result)

    ok_cls, reason_cls, _ = check_tool_execution_allowed(
        "赵六", route, pending=pending, history=history
    )
    assert ok_cls, reason_cls

    state = create_initial_state("赵六", gate_session)
    state.update(route)
    state["history"] = history
    dm_enter(
        gate_session,
        pending["intent"],
        pending["params"],
        pending["missing_fields"],
        ttl_seconds=600,
        reason="test_setup",
    )
    out = call_tool_node(state)
    if route.get("intent") == "DEPENDENT_TASKS":
        assert out.get("action") != Action.ASK_USER.value or "skip" in str(out)
    else:
        assert out.get("action") != Action.ASK_USER.value, reason_cls
