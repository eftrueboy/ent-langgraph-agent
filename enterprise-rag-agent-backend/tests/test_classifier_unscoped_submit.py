# -*- coding: utf-8 -*-
"""无业务域的提交/申请不得默认路由到任何工具。"""
import pytest

from services.intent import classify_intent
from services.intent.models import QueryType
from services.langgraph_agent.state import Action
from services.intent.confidence_routing import apply_confidence_routing
from services.planning import map_intent_to_route


@pytest.mark.gate
@pytest.mark.parametrize(
    "query",
    [
        "顺便帮提交申请",
        "帮我提交",
        "帮提交",
        "发起审批",
        "创建工单",
    ],
)
def test_unscoped_submit_must_clarify(query: str):
    result = classify_intent(query)
    assert result.query_type == QueryType.LOW_CONFIDENCE
    assert result.primary_intent is None
    route = map_intent_to_route(result)
    assert route["intent"] == "LOW_CONFIDENCE"


@pytest.mark.gate
@pytest.mark.parametrize(
    "query",
    [
        "帮提交请假申请",
        "帮我请假",
        "发起请假审批",
        "创建请假工单",
        "帮我请3天年假",
    ],
)
def test_scoped_leave_submit_still_works(query: str):
    result = classify_intent(query)
    assert result.query_type == QueryType.TOOL_ACTION
    assert result.primary_intent == "submit_leave_approval"


@pytest.mark.gate
def test_unscoped_submit_ask_user_message():
    from services.planning import plan_from_intent

    q = "顺便帮提交申请"
    result = classify_intent(q)
    _, meta = apply_confidence_routing(result, q, [])
    plan = plan_from_intent(result, meta, query=q, record_trace=False)
    assert plan.get("action") == Action.ASK_USER.value
    thought = plan.get("thought", "")
    assert "请假" in thought
    assert "报销" in thought
    assert "暂不支持" not in thought
