# -*- coding: utf-8 -*-
"""
LangGraph Agent 节点（按职责拆分，对外 API 不变）。

1. intent_classifier_node - 意图分类
2. planner_node / ask_user_node - 决策与追问
3. call_tool_node - 工具（见 call_tool_guard / call_tool_multi / call_tool_dag）
4. search_node - 检索
5. executor_node - 生成回答
6. handle_error_node - 错误
"""
from ._helpers import (
    get_employee_names,
    try_fill_missing,
    _format_direct_tool_answer,
    _finalize_tool_result,
    _prepare_tool_call_args,
)
from ._routing import (
    _subtask_to_dict,
    _build_hybrid_result,
    _build_parallel_tools_result,
    _build_tool_result,
    _confidence_state_fields,
)
from .intent_classifier import intent_classifier_node
from .query_preprocess import query_preprocess_node
from .planner import planner_node, ask_user_node
from .call_tool import call_tool_node
from .rewrite_query import rewrite_query_node
from .search import search_node
from .executor import executor_node
from .handle_error import handle_error_node

__all__ = [
    "get_employee_names",
    "try_fill_missing",
    "_format_direct_tool_answer",
    "_finalize_tool_result",
    "_prepare_tool_call_args",
    "_subtask_to_dict",
    "_build_hybrid_result",
    "_build_parallel_tools_result",
    "_build_tool_result",
    "_confidence_state_fields",
    "intent_classifier_node",
    "query_preprocess_node",
    "planner_node",
    "ask_user_node",
    "call_tool_node",
    "rewrite_query_node",
    "search_node",
    "executor_node",
    "handle_error_node",
]
