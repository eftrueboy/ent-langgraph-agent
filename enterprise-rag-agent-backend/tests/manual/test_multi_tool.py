# -*- coding: utf-8 -*-
"""多子句工具查询路由测试"""
import sys

sys.stdout.reconfigure(encoding="utf-8")

from tools.db_init import init_database
from services.intent import classify_intent
from services.planning import map_intent_to_route
from services.langgraph_agent.nodes import call_tool_node
from services.langgraph_agent.state import create_initial_state

init_database()

query = "李四在哪个部门？考勤怎么样"
result = classify_intent(query)
route = map_intent_to_route(result)

assert route["intent"] == "MULTI_TOOL", route
assert len(route["sub_tasks"]) == 2
assert route["sub_tasks"][1]["params"].get("name") == "李四"

state = create_initial_state(query, "test")
state.update(route)
out = call_tool_node(state)
assert out.get("skip_executor") is True
full = out.get("full_answer", "")
assert full, "应直出 full_answer"
assert "人力资源部" in full
assert "考勤" in full
assert "薪资" not in full
assert "📌" not in full
assert "【员工信息查询结果】" not in full
print("OK (MULTI_TOOL 跳过 Executor):", query)
print(full)
