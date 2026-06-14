# -*- coding: utf-8 -*-
"""G1：工具成功后 pending 清理（dm_on_tool_success / _finalize_tool_result）。"""
from __future__ import annotations

import uuid

import pytest

from services.dialogue_manager import dm_enter, dm_on_tool_success
from services.memory_service import (
    init_memory_backend,
    clear_pending_intent,
    get_pending_intent,
)
from services.langgraph_agent.nodes._helpers import _finalize_tool_result


@pytest.fixture
def g1_session():
    init_memory_backend()
    session_id = f"g1-{uuid.uuid4().hex[:8]}"
    clear_pending_intent(session_id)
    yield session_id
    clear_pending_intent(session_id)


@pytest.mark.gate
def test_dm_on_tool_success_clears_pending(g1_session: str):
    dm_enter(
        g1_session,
        "submit_reimbursement",
        {"employee_name": "赵六"},
        ["amount"],
        reason="test_setup",
    )
    dm_on_tool_success(g1_session, has_next_task=False)
    assert get_pending_intent(g1_session) is None


@pytest.mark.gate
def test_dm_on_tool_success_keeps_pending_when_has_next_task(g1_session: str):
    dm_enter(
        g1_session,
        "submit_leave_approval",
        {"employee_name": "张三"},
        ["leave_type"],
        reason="test_setup",
    )
    dm_on_tool_success(g1_session, has_next_task=True)
    pending = get_pending_intent(g1_session)
    assert pending is not None
    assert pending.get("intent") == "submit_leave_approval"


@pytest.mark.gate
def test_finalize_tool_result_skips_clear_on_error(g1_session: str):
    dm_enter(
        g1_session,
        "submit_reimbursement",
        {"employee_name": "赵六"},
        ["amount"],
        reason="test_setup",
    )
    _finalize_tool_result(
        g1_session,
        {"tool_result": {"status": "error", "message": "fail"}, "has_next_task": False},
    )
    assert get_pending_intent(g1_session) is not None


@pytest.mark.gate
def test_finalize_tool_result_clears_on_success(g1_session: str):
    dm_enter(
        g1_session,
        "submit_reimbursement",
        {"employee_name": "赵六", "amount": 500},
        [],
        reason="test_setup",
    )
    _finalize_tool_result(
        g1_session,
        {"tool_result": {"status": "success"}, "has_next_task": False},
    )
    assert get_pending_intent(g1_session) is None


@pytest.mark.gate
def test_finalize_tool_result_keeps_pending_on_dag_intermediate(g1_session: str):
    dm_enter(
        g1_session,
        "submit_leave_approval",
        {"employee_name": "王五", "_anchor_query": "帮我请假"},
        ["leave_type"],
        reason="test_setup",
    )
    _finalize_tool_result(
        g1_session,
        {"tool_result": {"status": "success"}, "has_next_task": True},
    )
    assert get_pending_intent(g1_session) is not None
