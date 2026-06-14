# -*- coding: utf-8 -*-
"""plan_from_intent 与 map_intent_to_route + planner 行为等价。"""
import pytest

from services.intent import classify_intent, apply_confidence_routing
from services.planning import map_intent_to_route
from services.langgraph_agent.state import create_initial_state
from services.planning import plan_from_intent
from services.langgraph_agent.nodes.planner import planner_node


@pytest.mark.parametrize(
    "query",
    [
        "年假有几天",
        "帮我请 3 天年假，从下周一",
        "我想请假",
        "张三的工资多少",
        "王五的年假还有多少天，顺便帮提交1天的年假申请",
    ],
)
def test_plan_from_intent_matches_route_intent(query):
    r = classify_intent(query)
    r2, meta = apply_confidence_routing(r, query)
    from services.planning import route_from_intent

    route = route_from_intent(
        r2, meta, query=query, session_id="__test__", record_trace=False
    )
    expected = map_intent_to_route(r2)
    assert route.get("intent") == expected.get("intent")
    assert route.get("missing_fields") == expected.get("missing_fields")


def test_planner_node_via_plan_context():
    q = "帮我请 3 天年假，从下周一"
    r = classify_intent(q)
    r2, meta = apply_confidence_routing(r, q)
    from services.planning import intent_result_to_understanding_state

    state = create_initial_state(q, "plan-ctx-test")
    state.update(intent_result_to_understanding_state(r2, meta))
    plan = planner_node(state)
    assert plan.get("intent") == "submit_leave_approval"
    assert plan.get("action") == "ASK_USER"


def test_route_has_no_action_plan_asks_user_on_missing_name():
    """route_from_intent 不含 action；缺姓名时 plan_from_intent → ASK_USER。"""
    from services.planning import route_from_intent, plan_from_intent

    q = "帮我请 3 天年假，从下周一"
    r = classify_intent(q)
    r2, meta = apply_confidence_routing(r, q)
    route = route_from_intent(r2, meta, query=q, record_trace=False)
    plan = plan_from_intent(r2, meta, query=q, session_id="__t__", record_trace=False)
    assert route.get("intent") == "submit_leave_approval"
    assert route.get("action") is None
    assert plan.get("action") == "ASK_USER"
