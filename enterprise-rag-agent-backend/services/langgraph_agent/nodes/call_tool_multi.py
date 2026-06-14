# -*- coding: utf-8 -*-
"""HYBRID / parallel（MULTI_TOOL）多工具执行（P0-4）。"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

from services.slot_schema import normalize_params_for_tool
from services.tool_service import compose_tool_answer, execute_tool
from ..state import AgentState, Message
from ._helpers import _format_direct_tool_answer, _finalize_tool_result
from .call_tool_guard import CallToolContext, RejectFn, validate_subtool

logger = logging.getLogger(__name__)


def _collect_tool_pairs(
    ctx: CallToolContext,
    reject: RejectFn,
    shared: Dict[str, Any],
    sub_tasks: List[Dict[str, Any]],
    log_prefix: str,
) -> Tuple[List[tuple], bool] | Dict[str, Any]:
    """执行子任务中的 tool 路由；失败时返回 reject dict。"""
    pairs = []
    any_success = False
    for task in sub_tasks:
        if task.get("route") != "tool":
            continue
        tool_name = task.get("tool_name")
        if not tool_name:
            continue
        blocked = validate_subtool(ctx, reject, tool_name, shared)
        if blocked is not None:
            return blocked
        args = dict(shared)
        args.update(task.get("params") or {})
        args = normalize_params_for_tool(tool_name, args)
        tool_call = {"tool": tool_name, "args": args}
        logger.info(
            "call_tool_multi_subtool_executing",
            extra={
                "session_id": ctx.session_id,
                "log_prefix": log_prefix,
                "tool_name": tool_name,
            },
        )
        tool_result = execute_tool(tool_call)
        pairs.append((tool_call, tool_result))
        if tool_result.get("status") == "success":
            any_success = True
    return pairs, any_success


def run_hybrid(ctx: CallToolContext, reject: RejectFn) -> Dict[str, Any]:
    """
    工具 + RAG：按 execution_order 执行。

    - tool_first（默认）：先查业务数据（tool），再 RAG 检索制度
    - rag_first：先 RAG 检索制度，replan_after_rag 在 RAG 完成后启动 tool

    tool_first 场景：replan_after_tool(hybrid) → has_rag=True → search 节点执行
    rag_first 场景：route_after_planner 已在 RAG 先执行；本函数仅处理 guard 拒绝路径
    """
    state = ctx.state
    shared = dict(ctx.params)
    collected = _collect_tool_pairs(
        ctx, reject, shared, state.get("sub_tasks") or [], "HYBRID 工具"
    )
    if isinstance(collected, dict):
        return collected
    pairs, any_success = collected
    combined = compose_tool_answer(state["query"], pairs) if pairs else ""
    logger.info(
        "call_tool_hybrid_completed",
        extra={"session_id": ctx.session_id, "any_success": any_success},
    )
    from services.planning.replan import replan_after_tool

    return {
        "tool_result": {
            "status": "success" if any_success else "error",
            "multi": True,
            "formatted": combined,
        },
        "rag_tasks": state.get("rag_tasks", []),
        **replan_after_tool("hybrid"),
    }


def run_parallel(ctx: CallToolContext, reject: RejectFn) -> Dict[str, Any]:
    """并行多工具（无依赖的多子句工具查询）。"""
    state = ctx.state
    shared = dict(ctx.params)
    collected = _collect_tool_pairs(
        ctx, reject, shared, state.get("sub_tasks") or [], "并行执行"
    )
    if isinstance(collected, dict):
        return collected
    pairs, any_success = collected
    combined = compose_tool_answer(state["query"], pairs) if pairs else "未查询到相关业务数据。"
    from services.planning.replan import replan_after_tool

    out: Dict[str, Any] = {
        "tool_result": {
            "status": "success" if any_success else "error",
            "multi": True,
            "formatted": combined,
        },
        **replan_after_tool("parallel"),
    }
    if any_success and pairs:
        from services.guardrails import finalize_output

        direct, _ok, _reason = finalize_output(_format_direct_tool_answer(combined))
        out["full_answer"] = direct
        out["skip_executor"] = True
        out["history"] = [
            Message(role="user", content=state["query"]),
            Message(role="assistant", content=direct),
        ]
        logger.info(
            "call_tool_parallel_direct_output",
            extra={"session_id": ctx.session_id, "pair_count": len(pairs)},
        )
    return _finalize_tool_result(ctx.session_id, out)
