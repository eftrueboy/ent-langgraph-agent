# -*- coding: utf-8 -*-
"""依赖任务 DAG：年假查询 + 提交申请。"""
import pytest

from tools.db_init import init_database
from services.intent import classify_intent
from services.planning import map_intent_to_route
from services.langgraph_agent.nodes import planner_node, call_tool_node
from services.langgraph_agent.state import create_initial_state, Action


@pytest.fixture(scope="module", autouse=True)
def _db():
    init_database()


def _run_dag_case(query: str) -> str:
    result = classify_intent(query)
    route = map_intent_to_route(result)

    assert route["intent"] == "DEPENDENT_TASKS"
    assert len(route["sub_tasks"]) == 2
    assert route["sub_tasks"][1].get("depends_on") == ["T1"]

    state = create_initial_state(query, "dag-test")
    state.update(route)

    plan = planner_node(state)
    state.update(plan)
    assert state["intent"] == "query_leave_balance"

    out1 = call_tool_node(state)
    remaining = (out1.get("execution_variables") or {}).get("remaining_days", 1)

    if remaining <= 0:
        assert out1.get("has_next_task") is False
        assert out1.get("skip_executor") is True
        formatted = out1.get("full_answer", "")
        assert "年假剩余" in formatted or "剩余" in formatted
        assert "未自动提交" in formatted
        assert "无法查询" not in formatted
        return formatted

    assert out1.get("has_next_task") is True
    assert "remaining_days" in (out1.get("execution_variables") or {})

    state.update(out1)
    out2 = call_tool_node(state)
    assert out2.get("skip_executor") is True
    formatted = out2.get("full_answer", "")
    assert "年假剩余" in formatted or "剩余" in formatted
    assert "无法查询" not in formatted
    assert "申请" in formatted or "提交" in formatted
    return formatted


@pytest.mark.gate
def test_dependent_dag_explicit_one_day_not_remaining():
    q = "王五的年假还有多少天，顺便帮提交1天的年假申请"
    result = classify_intent(q)
    assert result.query_type.value == "dependent_tasks"
    submit = next(st for st in result.sub_tasks if st.tool_name == "submit_leave_approval")
    assert submit.params.get("days") == 1
    assert submit.params.get("days") != "$remaining_days"


@pytest.mark.gate
def test_dependent_dag_collect_slots_keeps_pending_and_resume():
    """DAG 缺天数追问后 pending 须保留王五；续轮补「请1天年假，6月13日」勿再问姓名。"""
    from services.memory_service import (
        init_memory_backend,
        get_pending_intent,
        clear_pending_intent,
    )

    init_memory_backend()
    sid = "dag-slot-resume"
    clear_pending_intent(sid)

    q = "王五的年假还有多少天，顺便帮提交年假申请"
    route = map_intent_to_route(classify_intent(q))
    state = create_initial_state(q, sid)
    state.update(route)
    state.update(planner_node(state))
    out1 = call_tool_node(state)
    assert out1.get("keep_pending") is True
    assert "天数" in (out1.get("full_answer") or "")

    pending = get_pending_intent(sid)
    assert pending is not None
    params = pending.get("params") or {}
    assert params.get("employee_name") == "王五" or params.get("name") == "王五"
    assert "employee_name" not in (pending.get("missing_fields") or [])

    result2 = classify_intent(
        "请 1 天年假，6月13日",
        pending=pending,
        known_names=["王五"],
    )
    assert result2.primary_intent == "submit_leave_approval"
    p2 = result2.slots or {}
    assert p2.get("employee_name") == "王五" or p2.get("name") == "王五"
    assert "employee_name" not in (result2.missing or [])


@pytest.mark.parametrize("name", ["张三", "王五"])
def test_dependent_dag_leave_submit_asks_when_days_unspecified(name: str):
    """未写明天数时：查余额后追问天数，不得自动用 remaining_days 请满。"""
    q = f"{name}的年假还有多少天，顺便帮提交年假申请"
    result = classify_intent(q)
    route = map_intent_to_route(result)
    assert route["intent"] == "DEPENDENT_TASKS"
    submit = next(
        st
        for st in route["sub_tasks"]
        if (st.get("tool_name") if isinstance(st, dict) else st.tool_name)
        == "submit_leave_approval"
    )
    sp = submit if isinstance(submit, dict) else submit.params
    days_val = sp.get("days") if isinstance(sp, dict) else submit.params.get("days")
    assert days_val != "$remaining_days"

    state = create_initial_state(q, "dag-test-ask")
    state.update(route)
    state.update(planner_node(state))
    out1 = call_tool_node(state)
    assert out1.get("has_next_task") is False
    text = out1.get("full_answer", "")
    assert "年假剩余" in text or "剩余" in text
    assert "天数" in text or "开始日期" in text
    assert name in text or "剩余" in text
