# -*- coding: utf-8 -*-
"""DM G2（CLARIFY_GENERIC pending）与 G5（contextual → pending 单路径）。"""
from __future__ import annotations

import uuid

import pytest

from services.intent.models import QueryType
from services.intent.classifier_pending import (
    resolve_pending_clarify_generic,
    resolve_contextual_name_reply,
    resolve_pending_intent,
    synthesize_pending_from_name_reply,
)
from services.intent import classify_intent
from services.memory_service import (
    init_memory_backend,
    clear_pending_intent,
    get_pending_intent,
)
from services.write_action_flow import enter_clarify_generic


@pytest.fixture
def dm_session():
    init_memory_backend()
    session_id = f"dm-g2g5-{uuid.uuid4().hex[:8]}"
    clear_pending_intent(session_id)
    yield session_id
    clear_pending_intent(session_id)


@pytest.mark.gate
def test_enter_clarify_generic_writes_pending(dm_session: str):
    enter_clarify_generic(dm_session, "帮我查一下")
    pending = get_pending_intent(dm_session)
    assert pending is not None
    assert pending.get("state") == "CLARIFY_GENERIC"
    assert pending.get("intent") == "CLARIFY_GENERIC"
    assert (pending.get("params") or {}).get("_anchor_query") == "帮我查一下"


@pytest.mark.gate
def test_bare_unknown_name_not_vague():
    from services.vague_query import is_vague_query

    assert is_vague_query("赵七", []) is False


@pytest.mark.gate
def test_clarify_generic_person_anchor_plus_attendance():
    pending = {
        "state": "CLARIFY_GENERIC",
        "intent": "CLARIFY_GENERIC",
        "params": {"_anchor_query": "赵七"},
        "missing_fields": [],
    }
    result = resolve_pending_clarify_generic(
        "考勤", pending, known_names=["张三", "王五"]
    )
    assert result is not None
    assert result.query_type == QueryType.TOOL_QUERY
    assert result.primary_intent == "query_attendance"
    assert result.slots.get("name") == "赵七"
    assert result.missing == []


@pytest.mark.gate
def test_bare_name_routes_to_employee_info():
    result = classify_intent("赵七", known_names=["张三", "王五"])
    assert result.query_type == QueryType.TOOL_QUERY
    assert result.primary_intent == "query_employee_info"
    assert result.slots.get("name") == "赵七"


@pytest.mark.gate
def test_clarify_generic_resume_tool_query():
    pending = {
        "state": "CLARIFY_GENERIC",
        "intent": "CLARIFY_GENERIC",
        "params": {"_anchor_query": "帮我查一下"},
        "missing_fields": [],
    }
    result = resolve_pending_clarify_generic("张三的工资", pending, known_names=["张三"])
    assert result is not None
    assert result.query_type == QueryType.TOOL_QUERY
    assert result.primary_intent == "query_salary"


@pytest.mark.gate
def test_clarify_generic_resume_leave_info():
    pending = {
        "state": "CLARIFY_GENERIC",
        "intent": "CLARIFY_GENERIC",
        "params": {"_anchor_query": "帮我查一下"},
        "missing_fields": [],
    }
    result = resolve_pending_clarify_generic(
        "张三的请假信息", pending, known_names=["张三"]
    )
    assert result is not None
    assert result.query_type == QueryType.TOOL_QUERY
    assert result.primary_intent == "get_approval_status"
    assert result.slots.get("name") == "张三"


@pytest.mark.gate
def test_vague_then_follow_up_via_classify_intent(dm_session: str):
    pending = {
        "state": "CLARIFY_GENERIC",
        "intent": "CLARIFY_GENERIC",
        "params": {"_anchor_query": "帮我查一下"},
        "missing_fields": [],
    }
    result = classify_intent("李四的考勤", history=[], pending=pending, known_names=["李四"])
    assert result.query_type == QueryType.TOOL_QUERY
    assert result.primary_intent == "query_attendance"


@pytest.mark.gate
def test_synthesize_pending_from_name_reply():
    history = [
        {"role": "user", "content": "帮我请 3 天年假，从下周一"},
        {"role": "assistant", "content": "请问您是谁？请告诉我您的姓名（例如：我是张三）。"},
    ]
    synthetic = synthesize_pending_from_name_reply("王五", history, known_names=["王五"])
    assert synthetic is not None
    assert synthetic["intent"] == "submit_leave_approval"
    assert synthetic["state"] == "COLLECT_SLOTS"
    assert "employee_name" in synthetic["missing_fields"]


@pytest.mark.gate
def test_g5_contextual_equals_synthetic_pending_path():
    history = [
        {"role": "user", "content": "帮我请 3 天年假，从下周一"},
        {"role": "assistant", "content": "请问您是谁？请告诉我您的姓名（例如：我是张三）。"},
    ]
    synthetic = synthesize_pending_from_name_reply("王五", history, known_names=["王五"])
    via_pending = resolve_pending_intent(
        "王五", synthetic, history=history, known_names=["王五"]
    )
    via_contextual = resolve_contextual_name_reply(
        "王五", history, known_names=["王五"]
    )
    assert via_pending is not None
    assert via_contextual is not None
    assert via_pending.primary_intent == via_contextual.primary_intent == "submit_leave_approval"
    assert via_pending.missing == via_contextual.missing == []
    assert via_pending.slots.get("employee_name") == "王五"
