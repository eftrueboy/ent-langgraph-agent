# -*- coding: utf-8 -*-
"""classify_core 拆分回归。"""
import pytest

from services.intent.classify_core import classify_single, determine_type, extract_name
from services.intent.classifier_entry import classify_intent
from services.intent.models import ConfidenceLevel, QueryType


@pytest.mark.gate
def test_classify_core_leave_submit():
    qt, tool, *_ = determine_type("帮我请3天年假")
    assert qt == QueryType.TOOL_ACTION
    assert tool == "submit_leave_approval"


@pytest.mark.gate
def test_classify_core_extract_name():
    assert extract_name("张三的工资") == "张三"


@pytest.mark.gate
def test_reimburse_submit_with_amount_and_type():
    r = classify_intent("我想报销差旅费 500 元")
    assert r.query_type == QueryType.TOOL_ACTION
    assert r.primary_intent == "submit_reimbursement"
    assert r.confidence_level == ConfidenceLevel.HIGH
    assert r.slots.get("expense_type") == "差旅费"
    assert r.slots.get("amount") == 500.0
    assert "employee_name" in r.missing or "name" in r.missing


@pytest.mark.gate
def test_reimburse_process_inquiry_stays_rag():
    r = classify_intent("我想报销，应该怎么走流程")
    assert r.query_type == QueryType.RAG_QUERY
    assert r.primary_intent is None


@pytest.mark.gate
def test_query_my_approval_status_routes_to_tool():
    r = classify_intent("查询我的审批状态")
    assert r.query_type == QueryType.TOOL_QUERY
    assert r.primary_intent == "get_approval_status"
    assert r.confidence_level == ConfidenceLevel.HIGH
    assert "name" in r.missing or "employee_name" in r.missing


@pytest.mark.gate
def test_query_employee_info_by_name_pattern():
    r = classify_intent("查询张三的信息")
    assert r.query_type == QueryType.TOOL_QUERY
    assert r.primary_intent == "query_employee_info"
    assert r.slots.get("name") == "张三"
    assert r.confidence_level == ConfidenceLevel.HIGH


@pytest.mark.gate
@pytest.mark.parametrize(
    "query",
    ["考勤制度", "考勤管理办法", "公司的考勤规定"],
)
def test_attendance_policy_inquiry_is_rag_not_tool(query):
    r = classify_intent(query)
    assert r.query_type == QueryType.RAG_QUERY
    assert r.primary_intent is None


@pytest.mark.gate
def test_classifier_facade_matches_core():
    r_core = classify_single("我想报销，帮我提交一下")
    r_facade = classify_intent("我想报销，帮我提交一下")
    assert r_core.query_type == r_facade.query_type
    assert r_core.primary_intent == r_facade.primary_intent
