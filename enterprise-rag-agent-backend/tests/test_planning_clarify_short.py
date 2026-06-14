# -*- coding: utf-8 -*-
"""④ 短期：澄清单路径 + resolve_action 无 LOW_CONFIDENCE 冗余。"""
import pytest
from unittest.mock import patch

from services.intent import classify_intent, apply_confidence_routing
from services.intent.models import QueryType
from services.planning import plan_from_intent, plan_route_and_action, route_from_intent
from services.planning.clarify_decision import resolve_clarify_decision
from services.planning.plan_from_intent import resolve_action_from_route


@pytest.mark.gate
def test_resolve_action_no_low_confidence_branch():
    """LOW_CONFIDENCE 澄清不得由 resolve_action_from_route 硬编码。"""
    out = resolve_action_from_route(
        {"intent": "LOW_CONFIDENCE", "params": {}, "missing_fields": []},
        slot_fill_applied=True,
    )
    assert out.get("action") == "SEARCH"


@pytest.mark.gate
def test_ambiguous_leave_clarify_via_single_path():
    q = "我想请假"
    r = classify_intent(q)
    r2, meta = apply_confidence_routing(r, q)
    plan = plan_from_intent(r2, meta, query=q, record_trace=False)
    assert plan.get("action") == "ASK_USER"
    assert "假" in (plan.get("thought") or "")


@pytest.mark.gate
def test_tool_guard_clarify_via_resolve_clarify_after_route():
    """tool_guard 写入的 clarify_thought 在 route 后由 resolve_clarify_decision 统一消费。"""
    from unittest.mock import patch

    from services.intent.models import IntentResult, QueryType, ConfidenceLevel, RuleScore

    q = "顺便帮提交"
    ir = IntentResult(
        query_type=QueryType.TOOL_ACTION,
        primary_intent="submit_reimbursement",
        slots={},
        confidence=0.9,
        confidence_level=ConfidenceLevel.HIGH,
        rule_scores=RuleScore(),
    )
    meta: dict = {}
    # map 默认会带 missing_fields，会跳过 tool_guard；此处模拟槽位已齐但语境不足。
    bare_route = {"intent": "submit_reimbursement", "params": {}, "missing_fields": []}
    with patch(
        "services.intent.route_map.map_intent_to_route",
        return_value=bare_route,
    ):
        route_from_intent(ir, meta, query=q, record_trace=False)
    assert meta.get("clarify_thought")
    assert meta.get("clarify_source") == "rules:tool_guard"

    clarify = resolve_clarify_decision(ir, meta, q)
    assert clarify is not None
    assert clarify.get("source") == "rules:tool_guard"

    with patch(
        "services.intent.route_map.map_intent_to_route",
        return_value=bare_route,
    ):
        plan = plan_route_and_action(ir, meta, query=q, record_trace=False)
    assert plan.get("action") == "ASK_USER"
    assert plan.get("thought") == meta["clarify_thought"]


@pytest.mark.gate
def test_plan_route_single_resolve_clarify_call():
    q = "我想请假"
    r = classify_intent(q)
    r2, meta = apply_confidence_routing(r, q)
    with patch(
        "services.planning.clarify_decision.resolve_clarify_decision",
        wraps=resolve_clarify_decision,
    ) as clarify_fn:
        plan_route_and_action(r2, meta, query=q, record_trace=False)
        assert clarify_fn.call_count == 1


@pytest.mark.gate
def test_plan_action_skips_clarify_when_resolved():
    """plan_action clarify_resolved=True 不再调 resolve_clarify。"""
    q = "我想请假"
    r = classify_intent(q)
    r2, meta = apply_confidence_routing(r, q)
    from services.planning.plan_from_intent import plan_action_from_routed_state

    with patch(
        "services.planning.clarify_decision.resolve_clarify_decision",
        wraps=resolve_clarify_decision,
    ) as clarify_fn:
        plan_action_from_routed_state(
            {"intent": "SEARCH", "params": {}, "missing_fields": [], "slot_fill_applied": True},
            r2,
            meta,
            query=q,
            record_trace=False,
            clarify_resolved=True,
        )
        assert clarify_fn.call_count == 0


@pytest.mark.gate
def test_clarify_merge_preserves_intent_not_low_confidence():
    """
    Guard BLOCK（缺槽追问）→ Clarify 路径 → merge_from_history 后 slots 齐全
    → 正确产出 intent=submit_leave_approval，不得被覆盖为 LOW_CONFIDENCE。

    Regression: 之前第473行有 result["intent"] = "LOW_CONFIDENCE"
    导致 call_tool 阶段工具名为 LOW_CONFIDENCE 而报错。
    """
    from unittest.mock import patch, MagicMock

    # 模拟第二轮：pending 已写入，用户补了姓名，guard BLOCK 后 Clarify 路径
    # 场景："李四"（用户补充了姓名，history 中有"我想请假"锚点）
    mock_pending = {
        "state": "COLLECT_SLOTS",
        "intent": "submit_leave_approval",
        "params": {"_anchor_query": "我想请假"},
        "missing_fields": ["employee_name"],
    }

    mock_history = [
        {"role": "user", "content": "我想请假"},
        {"role": "assistant", "content": "请问您是谁？请告诉我您的姓名"},
    ]

    # intent_result：姓名已补全，anchor 保留了"我想请假"
    from services.intent.models import IntentResult, QueryType, ConfidenceLevel, RuleScore

    ir = IntentResult(
        query_type=QueryType.TOOL_ACTION,
        primary_intent="submit_leave_approval",
        slots={
            "employee_name": "李四",
            "_anchor_query": "我想请假",
        },
        missing=["leave_type", "days", "start_date"],
        confidence=0.9,
        confidence_level=ConfidenceLevel.HIGH,
        rule_scores=RuleScore(),
        route_transition="leave_name",
    )
    meta: dict = {}

    # guard 写入 clarify_thought（模拟 BLOCK）
    meta["clarify_thought"] = "请补充以下信息：leave_type, days, start_date"
    meta["clarify_source"] = "rules:tool_guard"

    plan = plan_route_and_action(
        ir, meta,
        query="李四",
        session_id="test-clarify-intent",
        history=mock_history,
        pending=mock_pending,
        record_trace=False,
    )

    # 核心断言：intent 必须是 submit_leave_approval，不能是 LOW_CONFIDENCE
    # resolve_action_from_route 的 CALL_TOOL 分支不显式返回 intent，
    # 所以通过 pending_params 中的 slots 验证（包含 employee_name 说明 intent=submit_leave_approval）
    assert plan.get("intent") != "LOW_CONFIDENCE", \
        f"intent 不得为 LOW_CONFIDENCE，实际为 {plan.get('intent')}"

    # slots 中有 employee_name 且 _anchor_query=我想请假，证明 intent=submit_leave_approval
    pending_params = plan.get("pending_params") or plan.get("slots") or {}
    assert pending_params.get("employee_name") == "李四", \
        f"pending_params 应包含 employee_name，实际为 {pending_params}"
    assert pending_params.get("_anchor_query") == "我想请假", \
        f"pending_params 应包含 _anchor_query，实际为 {pending_params}"

    # action 必须是 CALL_TOOL（slots 已由 history 补全）
    assert plan.get("action") == "CALL_TOOL", \
        f"action 应为 CALL_TOOL，实际为 {plan.get('action')}"
