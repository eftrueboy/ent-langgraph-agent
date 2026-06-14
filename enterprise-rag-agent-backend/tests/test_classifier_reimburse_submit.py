# -*- coding: utf-8 -*-
"""报销提交意图路由与多轮补槽。"""
import pytest

from services.intent import classify_intent
from services.intent.models import QueryType
from services.intent.classifier_entry import resolve_pending_intent
from services.langgraph_agent.state import Action
from services.planning import map_intent_to_route
from services.intent.confidence_routing import apply_confidence_routing


@pytest.mark.gate
def test_reimburse_submit_asks_name_first():
    q = "我想报销，帮我提交一下"
    result = classify_intent(q)
    assert result.query_type == QueryType.TOOL_ACTION
    assert result.primary_intent == "submit_reimbursement"
    assert "employee_name" in result.missing

    route = map_intent_to_route(result)
    assert route["intent"] == "submit_reimbursement"
    assert route["missing_fields"] == ["employee_name"]


@pytest.mark.gate
def test_reimburse_name_reply_passes_tool_guard():
    """补姓名短回复不得被 tool_guard 降级为 LOW_CONFIDENCE。"""
    from services.intent.tool_route_guard import validate_route_payload

    pending = {
        "intent": "submit_reimbursement",
        "params": {"_anchor_query": "我想报销，帮我提交一下"},
        "missing_fields": ["employee_name"],
    }
    history = [
        {"role": "user", "content": "我想报销，帮我提交一下"},
        {"role": "assistant", "content": "请问您是谁？请告诉我您的姓名（例如：我是张三）。"},
    ]
    result = classify_intent("赵六", history=history, pending=pending, known_names=["赵六"])
    route = map_intent_to_route(result)
    ok, reason, _ = validate_route_payload(
        "赵六", route, pending=pending, history=history
    )
    assert ok, reason
    assert route["intent"] in ("submit_reimbursement", "DEPENDENT_TASKS")
    assert result.primary_intent in ("submit_reimbursement", None)


@pytest.mark.gate
def test_reimburse_name_reply_recovers_anchor_without_pending_anchor():
    pending = {
        "intent": "submit_reimbursement",
        "params": {},
        "missing_fields": ["employee_name"],
    }
    history = [
        {"role": "user", "content": "我想报销，帮我提交一下"},
        {"role": "assistant", "content": "请问您是谁？请告诉我您的姓名（例如：我是张三）。"},
    ]
    result = resolve_pending_intent("赵六", pending, history=history, known_names=["赵六"])
    assert result is not None
    assert result.query_type == QueryType.TOOL_ACTION
    assert result.primary_intent == "submit_reimbursement"
    assert result.slots.get("employee_name") == "赵六"
    assert set(result.missing or []) >= {"expense_type", "amount"}


@pytest.mark.gate
def test_reimburse_submit_name_reply_continues_slot_collection():
    """单句报销提交 + 补姓名 → 继续追问费用/金额，不走 DAG。"""
    pending = {
        "intent": "submit_reimbursement",
        "params": {"_anchor_query": "我想报销，帮我提交一下"},
        "missing_fields": ["employee_name"],
    }
    history = [
        {"role": "user", "content": "我想报销，帮我提交一下"},
        {"role": "assistant", "content": "请问您是谁？请告诉我您的姓名（例如：我是张三）。"},
    ]
    result = resolve_pending_intent("张三", pending, history=history, known_names=["张三"])
    assert result is not None
    assert result.query_type == QueryType.TOOL_ACTION
    assert result.primary_intent == "submit_reimbursement"
    assert set(result.missing or []) >= {"expense_type", "amount"}


@pytest.mark.gate
def test_reimburse_hybrid_anchor_name_reply_triggers_dag():
    """RAG+报销混合 anchor（含「顺便」）补姓名后 → DEPENDENT_TASKS。"""
    anchor = "报销流程是什么，顺便帮我提交"
    pending = {
        "intent": "submit_reimbursement",
        "params": {"_anchor_query": anchor},
        "missing_fields": ["employee_name"],
    }
    history = [
        {"role": "user", "content": anchor},
        {"role": "assistant", "content": "请问您是谁？请告诉我您的姓名（例如：我是张三）。"},
    ]
    result = resolve_pending_intent("张三", pending, history=history, known_names=["张三"])
    assert result is not None
    assert result.query_type == QueryType.DEPENDENT_TASKS
    assert any(
        st.tool_name == "submit_reimbursement" for st in (result.sub_tasks or [])
    )
    assert any(st.route == "rag" for st in (result.sub_tasks or []))


@pytest.mark.gate
def test_reimburse_submit_name_reply_no_leave():
    """误设 pending 为请假时，补姓名也不应提交请假。"""
    pending = {
        "intent": "submit_leave_approval",
        "params": {"_anchor_query": "我想报销，帮我提交一下"},
        "missing_fields": ["employee_name"],
    }
    history = [
        {"role": "user", "content": "我想报销，帮我提交一下"},
        {"role": "assistant", "content": "请问您是谁？请告诉我您的姓名（例如：我是张三）。"},
        {"role": "user", "content": "事假，7月1，3天"},
    ]
    result = classify_intent("张三", history=history, pending=pending)
    assert result.primary_intent != "submit_leave_approval"


@pytest.mark.gate
def test_reimburse_amount_reply_ready_to_submit():
    """末轮补金额：槽位齐后应放行并准备调用工具。"""
    from services.intent.tool_route_guard import validate_route_payload, is_write_tool_ready

    pending = {
        "intent": "submit_reimbursement",
        "params": {
            "employee_name": "赵六",
            "_anchor_query": "差旅费",
        },
        "missing_fields": ["amount"],
    }
    history = [
        {"role": "user", "content": "我想报销，帮我提交一下"},
        {"role": "assistant", "content": "请问您是谁？"},
        {"role": "user", "content": "赵六"},
        {"role": "assistant", "content": "请问本次报销的费用类型是什么？"},
        {"role": "user", "content": "差旅费"},
        {"role": "assistant", "content": "请问报销金额是多少？"},
    ]
    result = classify_intent("500元", history=history, pending=pending, known_names=["赵六"])
    route = map_intent_to_route(result)
    assert route["intent"] == "submit_reimbursement"
    assert is_write_tool_ready(route)
    ok, reason, _ = validate_route_payload(
        "500元", route, pending=pending, history=history
    )
    assert ok, reason
    assert route["missing_fields"] == []


@pytest.mark.gate
def test_recover_anchor_ignores_slot_reply():
    from services.intent.tool_route_guard import recover_write_tool_anchor

    history = [
        {"role": "user", "content": "我想报销，帮我提交一下"},
        {"role": "user", "content": "差旅费"},
    ]
    anchor = recover_write_tool_anchor(
        {"params": {"_anchor_query": "差旅费"}},
        history=history,
    )
    assert anchor == "我想报销，帮我提交一下"


@pytest.mark.gate
def test_reimburse_process_still_rag():
    q = "我想报销，应该怎么走流程"
    result = classify_intent(q)
    assert result.query_type == QueryType.RAG_QUERY
    route = map_intent_to_route(result)
    assert route["intent"] == "SEARCH"
