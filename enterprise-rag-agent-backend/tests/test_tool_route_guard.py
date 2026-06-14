# -*- coding: utf-8 -*-
"""工具调用闸门：禁止默认/越权工具调用。"""
import pytest

from services.intent.tool_route_guard import (
    validate_tool_invoke,
    validate_route_payload,
    is_executable_tool,
)
from services.langgraph_agent.nodes._routing import _build_tool_result
from services.intent.models import IntentResult, QueryType, ConfidenceLevel, RuleScore


@pytest.mark.gate
def test_search_is_not_executable_tool():
    assert not is_executable_tool("SEARCH")
    assert not is_executable_tool(None)
    ok, reason = validate_tool_invoke("查工资", "SEARCH")
    assert not ok
    assert reason == "not_a_tool"


@pytest.mark.gate
def test_unscoped_submit_blocked():
    ok, reason = validate_tool_invoke("帮我提交", "submit_leave_approval")
    assert not ok
    assert reason == "unscoped_submit"


@pytest.mark.gate
def test_leave_submit_allowed_with_context():
    ok, _ = validate_tool_invoke("帮我请3天年假", "submit_leave_approval")
    assert ok


@pytest.mark.gate
def test_unknown_intent_not_default_tool():
    ir = IntentResult(
        query_type=QueryType.TOOL_QUERY,
        primary_intent="totally_unknown",
        slots={},
        confidence=0.5,
        confidence_level=ConfidenceLevel.MEDIUM,
        rule_scores=RuleScore(),
    )
    route = _build_tool_result(ir)
    assert route["intent"] == "LOW_CONFIDENCE"


@pytest.mark.gate
def test_wo_yao_leave_must_clarify_not_submit():
    from services.intent import classify_intent

    result = classify_intent("我要请假")
    assert result.query_type == QueryType.LOW_CONFIDENCE
    assert result.primary_intent is None


@pytest.mark.gate
def test_reimburse_submit_allowed_with_anchor_context():
    ok, _ = validate_tool_invoke(
        "赵六",
        "submit_reimbursement",
        context="我想报销，帮我提交一下",
    )
    assert ok


@pytest.mark.gate
def test_slot_continuation_skips_guard():
    from services.intent.tool_route_guard import is_slot_fill_continuation, validate_route_payload

    route = {
        "intent": "submit_reimbursement",
        "params": {"employee_name": "赵六", "_anchor_query": "我想报销，帮我提交一下"},
        "missing_fields": ["expense_type", "amount"],
    }
    assert is_slot_fill_continuation(route)
    ok, reason, _ = validate_route_payload("赵六", route)
    assert ok, reason


@pytest.mark.gate
def test_composite_route_validates_subtasks():
    route = {
        "intent": "HYBRID",
        "sub_tasks": [
            {"route": "tool", "tool_name": "query_salary"},
            {"route": "rag", "query": "婚假几天"},
        ],
    }
    ok, reason, _ = validate_route_payload("张三工资？婚假几天", route)
    assert ok

    bad = {
        "intent": "HYBRID",
        "sub_tasks": [
            {"route": "tool", "tool_name": "submit_leave_approval"},
        ],
    }
    ok, reason, _ = validate_route_payload("顺便帮提交", bad)
    assert not ok
