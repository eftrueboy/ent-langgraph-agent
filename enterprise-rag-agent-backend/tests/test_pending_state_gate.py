# -*- coding: utf-8 -*-
"""ind-5：pending.state 写入与黄金集 pending_after 断言。"""
from __future__ import annotations

import pytest

from evaluate_intent import _compare_pending_after
from services.dialogue_manager import dm_enter
from services.intent import classify_intent, apply_confidence_routing
from services.memory_service import (
    init_memory_backend,
    clear_pending_intent,
    get_pending_intent,
)
from services.planning import plan_from_intent


@pytest.mark.gate
def test_plan_from_intent_writes_clarify_leave():
    init_memory_backend()
    sid = "gate-pending-clarify-leave"
    clear_pending_intent(sid)
    q = "我想请假"
    r = classify_intent(q)
    r2, meta = apply_confidence_routing(r, q)
    plan = plan_from_intent(r2, meta, query=q, session_id=sid, record_trace=False)
    assert plan.get("action") == "ASK_USER"
    pending = get_pending_intent(sid)
    assert pending is not None
    assert pending.get("state") == "CLARIFY_LEAVE"
    assert pending.get("intent") == "submit_leave_approval"
    clear_pending_intent(sid)


@pytest.mark.gate
def test_plan_from_intent_writes_collect_slots_on_missing_name():
    init_memory_backend()
    sid = "gate-pending-collect-slots"
    clear_pending_intent(sid)
    q = "帮我请 3 天年假，从下周一"
    r = classify_intent(q)
    r2, meta = apply_confidence_routing(r, q)
    plan = plan_from_intent(r2, meta, query=q, session_id=sid, record_trace=False)
    assert plan.get("action") == "ASK_USER"
    pending = get_pending_intent(sid)
    assert pending is not None
    assert pending.get("state") == "COLLECT_SLOTS"
    assert pending.get("intent") == "submit_leave_approval"
    assert "employee_name" in (pending.get("missing_fields") or [])
    clear_pending_intent(sid)


@pytest.mark.gate
def test_dm_enter_persists_explicit_state():
    init_memory_backend()
    sid = "gate-dm-enter-state"
    clear_pending_intent(sid)
    dm_enter(
        sid,
        "submit_reimbursement",
        {"_anchor_query": "我想报销"},
        ["employee_name", "amount"],
        reason="gate_test",
    )
    pending = get_pending_intent(sid)
    assert pending is not None
    assert pending.get("state") == "COLLECT_SLOTS"
    clear_pending_intent(sid)


@pytest.mark.gate
@pytest.mark.parametrize(
    "query,expected",
    [
        (
            "我想请假",
            {"state": "CLARIFY_LEAVE", "intent": "submit_leave_approval"},
        ),
        (
            "顺便帮提交申请",
            {"state": "CLARIFY_GENERIC", "intent": "CLARIFY_GENERIC"},
        ),
        (
            "帮我请 3 天年假，从下周一",
            {"state": "COLLECT_SLOTS", "intent": "submit_leave_approval"},
        ),
    ],
)
def test_compare_pending_after_helper(query, expected):
    errors = _compare_pending_after(query, {"pending_after": expected})
    assert errors == [], errors
