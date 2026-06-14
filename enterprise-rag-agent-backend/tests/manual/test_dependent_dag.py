# -*- coding: utf-8 -*-
"""依赖任务 DAG：年假查询 + 提交申请"""
import sys

sys.stdout.reconfigure(encoding="utf-8")

from tools.db_init import init_database
from services.intent import classify_intent
from services.planning import map_intent_to_route
from services.langgraph_agent.nodes import planner_node, call_tool_node
from services.langgraph_agent.state import create_initial_state, Action

init_database()


def run_dag_case(query: str) -> str:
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


for name in ("张三", "王五"):
    q = f"{name}的年假还有多少天，顺便帮提交年假申请"
    text = run_dag_case(q)
    print(f"OK: {q}")
    print(text)
    print("---")
