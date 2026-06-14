"""
LangGraph Agent 边定义

【边类型】
1. 条件边（Conditional Edge）- 根据状态路由
2. 普通边（Normal Edge）- 固定路由
"""
from typing import Literal

from .state import AgentState, Action


def has_fatal_error(state: AgentState) -> bool:
    """存在 error 且尚无可用 full_answer 时走 handle_error。"""
    return bool(state.get("error")) and not (state.get("full_answer") or "").strip()


def route_after_planner(
    state: AgentState,
) -> Literal["ask_user", "call_tool", "search"]:
    """
    Planner 决策后的路由

    Returns:
        - "ask_user": 需要询问用户
        - "call_tool": 调用工具（含 MULTI 并行多工具）
        - "search": 知识库检索
    """
    action = state.get("action", "")

    if action == Action.ASK_USER.value:
        return "ask_user"
    if action in (Action.CALL_TOOL.value, Action.MULTI.value):
        # P2b: execution_order=rag_first → 先 RAG（制度检索）再决定是否执行 tool
        if (
            state.get("execution_mode") == "hybrid"
            and state.get("execution_order") == "rag_first"
        ):
            return "search"
        return "call_tool"
    return "search"


def route_after_call_tool(
    state: AgentState,
) -> Literal["ask_user", "executor", "call_tool", "search", "handle_error", "__end__"]:
    """
    工具调用后的路由

    Returns:
        - "handle_error": 工具/检索阶段致命错误
        - "ask_user": 需要询问用户补充参数
        - "call_tool": 有下一个任务，继续执行工具
        - "search": 有待执行的 RAG 任务
        - "executor": 进入回答生成节点（单工具 / DAG 完成）
        - "__end__": MULTI_TOOL 已直出 full_answer，跳过 Executor
    """
    if has_fatal_error(state):
        return "handle_error"

    action = state.get("action", "")
    if action == Action.ASK_USER.value:
        return "ask_user"

    if state.get("skip_executor") and state.get("full_answer"):
        return "__end__"

    has_next_task = state.get("has_next_task", False)
    execution_complete = state.get("execution_complete", False)

    if has_next_task and not execution_complete:
        return "call_tool"

    rag_tasks = state.get("rag_tasks", [])
    if rag_tasks and not execution_complete:
        return "search"

    return "executor"


def route_after_search(
    state: AgentState,
) -> Literal["call_tool", "executor", "handle_error", "ask_user"]:
    """检索后的路由。"""
    if has_fatal_error(state):
        return "handle_error"
    if state.get("action") == Action.ASK_USER.value:
        return "ask_user"
    if state.get("has_next_task", False):
        return "call_tool"
    return "executor"


def should_continue(state: AgentState) -> Literal["__end__", "executor", "handle_error"]:
    """
    Executor 之后是否继续或结束。

    Returns:
        - "handle_error": 生成失败且无 full_answer
        - "executor": 仍有工具/检索结果待汇总（少见）
        - "__end__": 结束
    """
    if has_fatal_error(state):
        return "handle_error"

    if state.get("full_answer"):
        return "__end__"

    if state.get("tool_result") or state.get("search_context"):
        return "executor"

    return "__end__"
