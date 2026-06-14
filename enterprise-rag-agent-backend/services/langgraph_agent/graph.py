"""
LangGraph Agent 图构建

【职责】
- 构建 StateGraph
- 添加节点和边
- 编译图
- 提供检查点持久化支持
"""
import json
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from .state import AgentState, create_initial_state
from services.session_history import load_prior_history
from .nodes import (
    intent_classifier_node,
    query_preprocess_node,
    planner_node,
    ask_user_node,
    call_tool_node,
    rewrite_query_node,
    search_node,
    executor_node,
    handle_error_node,
)
from .edges import (
    route_after_planner,
    route_after_call_tool,
    route_after_search,
    should_continue,
)


def build_graph() -> StateGraph:
    """
    构建 LangGraph

    【流程】
    query_preprocess → intent_classifier → planner
        → [ask_user | call_tool | rewrite_query → search] → executor → END
                            ↓
                         ask_user → END（等待下一轮 /ask）
    任意阶段 fatal error → handle_error → END

    【图结构】
    query_preprocess → intent_classifier → planner
         ├─ ask_user ─────────────────────────→ END
         ├─ call_tool ─┬─ search ─┬─ executor ─┬─ END
         │             │          │            └─ handle_error → END
         └─ search ────┘          └─ (fatal error 各节点可进 handle_error)

    【P0 修复】
    - query_preprocess：在意图分类前做代词消解 + 轻量 rewrite
    - rewrite_query 节点保留（RAG 检索路径的显式子步骤），但通过
      preprocess_resolved 标记避免重复调用 LLM
    """
    # 创建图
    graph = StateGraph(AgentState)

    # 添加节点
    graph.add_node("query_preprocess", query_preprocess_node)
    graph.add_node("intent_classifier", intent_classifier_node)
    graph.add_node("planner", planner_node)
    graph.add_node("ask_user", ask_user_node)
    graph.add_node("call_tool", call_tool_node)
    graph.add_node("rewrite_query", rewrite_query_node)
    graph.add_node("search", search_node)
    graph.add_node("executor", executor_node)
    graph.add_node("handle_error", handle_error_node)

    # 设置入口
    graph.set_entry_point("query_preprocess")

    # 查询预处理 → 意图分类 → 规划
    graph.add_edge("query_preprocess", "intent_classifier")
    graph.add_edge("intent_classifier", "planner")

    # Planner 条件边
    graph.add_conditional_edges(
        "planner",
        route_after_planner,
        {
            "ask_user": "ask_user",
            "call_tool": "call_tool",
            "search": "rewrite_query",
        }
    )

    graph.add_edge("rewrite_query", "search")

    # 询问用户后结束本轮；下一轮 /ask 从 intent_classifier 重新进入
    graph.add_edge("ask_user", END)

    # call_tool 条件边：MULTI_TOOL 直出结束 / 单工具与 DAG 走 Executor
    graph.add_conditional_edges(
        "call_tool",
        route_after_call_tool,
        {
            "ask_user": "ask_user",
            "call_tool": "call_tool",
            "search": "rewrite_query",
            "executor": "executor",
            "handle_error": "handle_error",
            "__end__": END,
        }
    )

    graph.add_conditional_edges(
        "search",
        route_after_search,
        {
            "call_tool": "call_tool",
            "executor": "executor",
            "handle_error": "handle_error",
            "ask_user": "ask_user",
        }
    )

    graph.add_conditional_edges(
        "executor",
        should_continue,
        {
            "executor": "executor",
            "handle_error": "handle_error",
            "__end__": END,
        }
    )

    # 错误处理
    graph.add_edge("handle_error", END)

    return graph


def compile_graph(checkpointer=None):
    """
    编译图

    Args:
        checkpointer: 检查点持久化器（可选）

    Returns:
        CompiledStateGraph: 编译后的图
    """
    graph = build_graph()

    # 使用内存检查点（默认）
    if checkpointer is None:
        checkpointer = MemorySaver()

    return graph.compile(checkpointer=checkpointer)


# 全局编译后的图
_agent = None
_checkpointer = None


def get_agent(checkpointer=None):
    """
    获取 Agent 实例（单例）

    Args:
        checkpointer: 检查点持久化器

    Returns:
        CompiledStateGraph: 编译后的图
    """
    global _agent, _checkpointer

    if _agent is None or checkpointer is not _checkpointer:
        _agent = compile_graph(checkpointer)
        _checkpointer = checkpointer

    return _agent


def create_checkpointer(backend: str = "memory") -> MemorySaver:
    """
    创建检查点持久化器

    Args:
        backend: 持久化后端 ("memory" | "sqlite" | "redis")

    Returns:
        检查点持久化器
    """
    if backend == "memory":
        return MemorySaver()

    # TODO: 支持其他后端
    # - SqliteSaver: SQLite 持久化
    # - RedisSaver: Redis 持久化
    # - PostgresSaver: PostgreSQL 持久化

    return MemorySaver()


# 异步调用支持
async def ainvoke(query: str, session_id: str, config: dict = None):
    """
    异步调用 Agent

    Args:
        query: 用户问题
        session_id: 会话 ID
        config: LangGraph 配置（包含 thread_id 等）

    Returns:
        dict: 执行结果
    """
    agent = get_agent()

    # 默认配置
    if config is None:
        config = {"configurable": {"thread_id": session_id}}

    prior = load_prior_history(session_id)
    initial_state = create_initial_state(
        query, session_id, prior_history=prior
    )

    result = await agent.ainvoke(initial_state, config)

    return result


def invoke(query: str, session_id: str, config: dict = None):
    """
    同步调用 Agent

    Args:
        query: 用户问题
        session_id: 会话 ID
        config: LangGraph 配置

    Returns:
        dict: 执行结果
    """
    agent = get_agent()

    if config is None:
        config = {"configurable": {"thread_id": session_id}}

    prior = load_prior_history(session_id)
    initial_state = create_initial_state(
        query, session_id, prior_history=prior
    )

    result = agent.invoke(initial_state, config)

    return result


# 流式调用支持
async def astream(query: str, session_id: str, config: dict = None):
    """
    异步流式调用 Agent

    Yields:
        dict: 增量更新状态
    """
    agent = get_agent()

    if config is None:
        config = {"configurable": {"thread_id": session_id}}

    prior = load_prior_history(session_id)
    initial_state = create_initial_state(
        query, session_id, prior_history=prior
    )

    async for event in agent.astream(initial_state, config):
        yield event


if __name__ == "__main__":
    # 测试
    result = invoke("张三的工资多少", "test_session")
    print(json.dumps(result, ensure_ascii=False, indent=2))
