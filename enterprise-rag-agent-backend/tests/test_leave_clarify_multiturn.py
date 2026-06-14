# -*- coding: utf-8 -*-
"""请假澄清 → 补槽 → 补姓名 → 执行工具（与报销共用闸门逻辑）。"""
import pytest

from services.intent import classify_intent
from services.intent.classifier_entry import resolve_pending_intent
from services.intent.models import QueryType
from services.intent.tool_route_guard import (
    check_tool_execution_allowed,
    is_write_tool_ready,
)
from services.planning import map_intent_to_route


@pytest.mark.gate
def test_leave_clarify_then_slots_then_name():
    clarify_pending = {
        "intent": "submit_leave_approval",
        "params": {"_anchor_query": "我想请假"},
        "missing_fields": ["leave_type", "start_date", "days"],
        "state": "CLARIFY_LEAVE",
    }
    history = [
        {"role": "user", "content": "我想请假"},
        {
            "role": "assistant",
            "content": "您是想知道请假流程和制度，还是要我帮您提交请假申请？",
        },
    ]
    slots = resolve_pending_intent(
        "事假，8月1日，1天。",
        clarify_pending,
        history=history,
    )
    assert slots is not None
    assert slots.primary_intent == "submit_leave_approval"
    assert "employee_name" in slots.missing

    name_pending = {
        "intent": "submit_leave_approval",
        "params": {
            **slots.slots,
            "_anchor_query": "我想请假",
        },
        "missing_fields": ["employee_name"],
    }
    history.extend(
        [
            {"role": "user", "content": "事假，8月1日，1天。"},
            {"role": "assistant", "content": "请问您是谁？请告诉我您的姓名（例如：我是张三）。"},
        ]
    )
    ready = resolve_pending_intent(
        "王五", name_pending, history=history, known_names=["王五"]
    )
    assert ready is not None
    assert ready.query_type == QueryType.TOOL_ACTION
    assert ready.missing == []

    route = map_intent_to_route(ready)
    assert route["intent"] == "submit_leave_approval"
    assert is_write_tool_ready(route)
    ok, reason, _ = check_tool_execution_allowed(
        "王五", route, pending=name_pending, history=history
    )
    assert ok, reason


@pytest.mark.gate
def test_leave_clarify_first_turn_is_low_confidence():
    result = classify_intent("我想请假")
    assert result.query_type == QueryType.LOW_CONFIDENCE
