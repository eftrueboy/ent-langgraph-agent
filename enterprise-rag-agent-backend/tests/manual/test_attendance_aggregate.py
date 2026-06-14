# -*- coding: utf-8 -*-
"""考勤汇总查询：某天谁迟到"""
import sys

sys.stdout.reconfigure(encoding="utf-8")

from tools.db_init import init_database
from services.intent import classify_intent
from services.langgraph_agent.nodes import (
    intent_classifier_node,
    planner_node,
    call_tool_node,
)
from services.langgraph_agent.state import create_initial_state, Action

init_database()

query = "2026-05-17 谁迟到了"
result = classify_intent(query)
assert result.primary_intent == "query_attendance"
assert result.slots.get("date") == "2026-05-17"
assert result.slots.get("status") == "late"
assert result.missing == []

state = create_initial_state(query, "att-test")
state.update(intent_classifier_node(state))
plan = planner_node(state)
assert plan["action"] == Action.CALL_TOOL.value
state.update(plan)

out = call_tool_node(state)
formatted = (out.get("tool_result") or {}).get("formatted") or ""
if not formatted:
    from services.tool_service import generate_fallback_summary
    tr = out.get("tool_result", {})
    formatted = generate_fallback_summary(
        {"tool": "query_attendance", "args": tr.get("args", {})}, tr
    )

assert "张三" in formatted
assert "迟到" in formatted
assert "2026-05-17" in formatted
print("OK:", query)
print(formatted)
