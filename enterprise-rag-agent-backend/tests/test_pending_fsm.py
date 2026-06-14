# -*- coding: utf-8 -*-
"""Pending 状态机 ind-8：调度表与 transition 行为。"""
from __future__ import annotations

import pytest

from services.intent.models import QueryType
from services.intent.pending_fsm import (
    PendingSnapshot,
    PendingTransition,
    advance_pending,
    resume_from_history_name,
    synthesize_pending_from_history,
)


@pytest.mark.gate
def test_snapshot_clarify_generic():
    snap = PendingSnapshot.from_raw(
        {
            "state": "CLARIFY_GENERIC",
            "intent": "CLARIFY_GENERIC",
            "params": {"_anchor_query": "帮我查一下"},
            "missing_fields": [],
        }
    )
    assert snap is not None
    assert snap.is_clarify_generic


@pytest.mark.gate
def test_advance_clarify_generic():
    pending = {
        "state": "CLARIFY_GENERIC",
        "intent": "CLARIFY_GENERIC",
        "params": {"_anchor_query": "帮我查一下"},
        "missing_fields": [],
    }
    result = advance_pending("张三的工资", pending, known_names=["张三"])
    assert result is not None
    assert result.query_type == QueryType.TOOL_QUERY
    assert result.primary_intent == "query_salary"
    assert any("CLARIFY_GENERIC" in line for line in (result.reasoning or []))


@pytest.mark.gate
def test_advance_reimburse_name_continues_slots():
    pending = {
        "intent": "submit_reimbursement",
        "params": {"_anchor_query": "我想报销，帮我提交一下"},
        "missing_fields": ["employee_name"],
    }
    history = [
        {"role": "user", "content": "我想报销，帮我提交一下"},
        {"role": "assistant", "content": "请问您是谁？"},
    ]
    result = advance_pending("赵六", pending, history=history, known_names=["赵六"])
    assert result is not None
    assert result.query_type == QueryType.TOOL_ACTION
    assert result.primary_intent == "submit_reimbursement"
    assert set(result.missing or []) >= {"expense_type", "amount"}


@pytest.mark.gate
def test_advance_reimburse_hybrid_dag():
    anchor = "报销流程是什么，顺便帮我提交"
    pending = {
        "intent": "submit_reimbursement",
        "params": {"_anchor_query": anchor},
        "missing_fields": ["employee_name"],
    }
    history = [
        {"role": "user", "content": anchor},
        {"role": "assistant", "content": "请问您是谁？"},
    ]
    result = advance_pending("张三", pending, history=history, known_names=["张三"])
    assert result is not None
    assert result.query_type == QueryType.DEPENDENT_TASKS
    reasoning = " ".join(result.reasoning or [])
    assert "姓名后走DAG" in reasoning


@pytest.mark.gate
def test_resume_from_history_single_path():
    history = [
        {"role": "user", "content": "帮我请 3 天年假，从下周一"},
        {"role": "assistant", "content": "请问您是谁？请告诉我您的姓名。"},
    ]
    synthetic = synthesize_pending_from_history("王五", history, known_names=["王五"])
    assert synthetic is not None
    via_fsm = resume_from_history_name("王五", history, known_names=["王五"])
    assert via_fsm is not None
    assert via_fsm.primary_intent == "submit_leave_approval"
