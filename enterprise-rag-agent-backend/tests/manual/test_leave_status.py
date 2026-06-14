# -*- coding: utf-8 -*-
"""请假记录查询：李四最近请假了吗"""
import sys

sys.stdout.reconfigure(encoding="utf-8")

from tools.db_init import init_database
from services.intent import classify_intent, extract_name
from services.langgraph_agent.nodes import (
    intent_classifier_node,
    planner_node,
    call_tool_node,
)
from services.langgraph_agent.state import create_initial_state, Action

init_database()

assert extract_name("李四最近请假了吗") == "李四"
assert extract_name("2026-05-17 谁迟到了") is None

query = "李四最近请假了吗"
result = classify_intent(query)
assert result.primary_intent == "get_approval_status"
assert result.slots.get("name") == "李四" or result.slots.get("employee_name") == "李四"

state = create_initial_state(query, "leave-test")
state.update(intent_classifier_node(state))
plan = planner_node(state)
assert plan["action"] == Action.CALL_TOOL.value
state.update(plan)

out = call_tool_node(state)
assert out.get("skip_executor") is True
text = out.get("full_answer", "")
assert "李四" in text
assert "病假" in text or "请假" in text
assert "未找到相关信息" not in text
print("OK:", query)
print(text)
