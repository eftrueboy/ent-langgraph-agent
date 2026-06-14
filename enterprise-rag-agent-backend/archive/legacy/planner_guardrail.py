"""
【已归档 — 勿在生产代码中引用】
见 archive/legacy/README.md。

Planner 输出护栏：校正 action、检索词与工具/知识库路由一致性。
from typing import Tuple

from archive.legacy.planner_rules import (
    apply_direct_answer_guardrail,
    needs_search,
    needs_tool_call,
)

ALLOWED_ACTIONS = frozenset({"SEARCH", "CALL_TOOL", "DIRECT_ANSWER"})


def apply_planner_guardrails(
    query: str,
    action: str,
    thought: str,
    initial_query: str,
    is_mixed: bool,
    from_l1_clear: bool = False,
) -> Tuple[str, str, str]:
    """
    应用护栏规则
    :param from_l1_clear: 是否来自 L1 的明确指令（明确指令不应被覆盖）
    """
    action = (action or "SEARCH").strip().upper()
    if action not in ALLOWED_ACTIONS:
        print(f"DEBUG: [Guardrail] 非法 action={action}，降级为 SEARCH")
        action = "SEARCH"
        thought = "规划结果无效，已转为知识库检索。"

    # L1 明确指令不应被 Guardrail 覆盖
    if from_l1_clear and action == "CALL_TOOL":
        print("DEBUG: [Guardrail] L1 明确指令 CALL_TOOL，保留原决策")
        return action, thought, initial_query

    if not is_mixed:
        if action == "SEARCH" and needs_tool_call(query) and not needs_search(query):
            print("DEBUG: [Guardrail] SEARCH 但仅需工具数据，转为 CALL_TOOL")
            action = "CALL_TOOL"
            thought = "问题仅需查询企业结构化数据，已转为工具调用。"

        if action == "CALL_TOOL" and not needs_tool_call(query) and needs_search(query):
            print("DEBUG: [Guardrail] CALL_TOOL 但仅需知识库，转为 SEARCH")
            action = "SEARCH"
            thought = "问题仅需查阅企业制度文档，已转为知识库检索。"

    if action == "SEARCH" and not (initial_query or "").strip():
        initial_query = query
        print("DEBUG: [Guardrail] SEARCH 检索词为空，使用用户原问")

    guard_action, guard_thought = apply_direct_answer_guardrail(query, action)
    action = guard_action
    if guard_thought:
        thought = guard_thought

    if action == "CALL_TOOL" and not (initial_query or "").strip():
        initial_query = query

    return action, thought, initial_query


def guard_plan_from_llm(
    query: str,
    plan_data: dict,
    is_mixed: bool,
    from_l1_clear: bool = False,
) -> Tuple[str, str, str]:
    action = plan_data.get("action", "SEARCH")
    thought = plan_data.get("thought", "正在处理...")
    initial_query = plan_data.get("search_query", query) or query
    return apply_planner_guardrails(query, action, thought, initial_query, is_mixed, from_l1_clear)
