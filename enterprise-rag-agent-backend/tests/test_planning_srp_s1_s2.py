# -*- coding: utf-8 -*-
"""S1/S2：pending 单入口 + 澄清不重复。"""
import pytest
from unittest.mock import patch

from services.intent import classify_intent, apply_confidence_routing
from services.planning import plan_from_intent, plan_route_and_action
from services.planning.plan_from_intent import (
    plan_action_from_routed_state,
    resolve_action_from_route,
)
from services.planning.clarify_decision import resolve_clarify_decision


@pytest.mark.gate
def test_multi_tool_missing_name_uses_enter_slot_collection():
    """S1：MULTI_TOOL 缺姓名统一 enter_slot_collection（禁止 resolve_action 直连 dm_enter）。"""
    state = {
        "intent": "MULTI_TOOL",
        "params": {},
        "missing_fields": ["name"],
        "sub_tasks": [
            {"task_id": "T1", "route": "tool", "tool_name": "query_employee_info"},
            {"task_id": "T2", "route": "tool", "tool_name": "query_attendance"},
        ],
        "query": "在哪个部门？考勤怎么样",
        "session_id": "__s1_multi__",
    }
    with patch(
        "services.write_action_flow.enter_slot_collection",
        return_value="请问您想查询哪位员工的信息？",
    ) as enter:
        out = resolve_action_from_route(state, slot_fill_applied=True)
        assert out.get("action") == "ASK_USER"
        assert out.get("pending_intent") == "query_employee_info"
        enter.assert_called_once()
        kwargs = enter.call_args.kwargs
        assert kwargs.get("reason") == "multi_tool_collect"


@pytest.mark.gate
def test_plan_route_skips_duplicate_clarify_decision():
    """S2：plan_route_and_action 全流程只 resolve_clarify_decision 一次。"""
    q = "我想请假"
    r = classify_intent(q)
    r2, meta = apply_confidence_routing(r, q)

    with patch(
        "services.planning.clarify_decision.resolve_clarify_decision",
        wraps=resolve_clarify_decision,
    ) as clarify_fn:
        plan = plan_route_and_action(
            r2, meta, query=q, session_id="__s2__", record_trace=False
        )
        assert clarify_fn.call_count == 1
    assert plan.get("action") == "ASK_USER"


@pytest.mark.gate
def test_plan_action_direct_still_runs_clarify_when_not_resolved():
    q = "我想请假"
    r = classify_intent(q)
    r2, meta = apply_confidence_routing(r, q)
    with patch(
        "services.planning.clarify_decision.resolve_clarify_decision",
        wraps=resolve_clarify_decision,
    ) as clarify_fn:
        plan_action_from_routed_state(
            {"intent": "LOW_CONFIDENCE", "params": {}, "missing_fields": []},
            r2,
            meta,
            query=q,
            record_trace=False,
            clarify_resolved=False,
        )
        assert clarify_fn.call_count == 1
