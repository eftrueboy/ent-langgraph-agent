# -*- coding: utf-8 -*-
"""
工具调用节点（P0-4 薄入口）。

执行模式拆分：
- call_tool_guard：闸门与上下文
- call_tool_multi：HYBRID / parallel
- call_tool_dag：单工具与 DEPENDENT_TASKS
"""
import logging
from typing import Dict, Any

from ..conversation_phase import ConversationPhase, with_phase
from ..state import AgentState, Action
from .call_tool_guard import (
    build_call_tool_context,
    make_reject_fn,
    validate_entry_guard,
)
from .call_tool_multi import run_hybrid, run_parallel
from .call_tool_dag import run_single_or_dependent

logger = logging.getLogger(__name__)


def call_tool_node(state: AgentState) -> Dict[str, Any]:
    """调用工具节点"""
    logger.info(
        "call_tool_node_started",
        extra={
            "session_id": state.get("session_id"),
            "action": state.get("action"),
            "intent": state.get("intent"),
            "slots": state.get("slots"),
            "missing": state.get("missing"),
            "pending_intent": state.get("pending_intent"),
            "pending_params_keys": list((state.get("pending_params") or {}).keys()),
            "pending_missing": state.get("pending_missing"),
            "execution_mode": state.get("execution_mode", ""),
        },
    )

    ctx = build_call_tool_context(state)
    reject = make_reject_fn(ctx)

    blocked = validate_entry_guard(ctx, reject)
    if blocked is not None:
        return _phase_for_call_tool(blocked)

    execution_mode = state.get("execution_mode", "")
    action = state.get("action", "")
    if execution_mode == "hybrid":
        return _phase_for_call_tool(run_hybrid(ctx, reject))
    if execution_mode == "parallel" or action == Action.MULTI.value:
        return _phase_for_call_tool(run_parallel(ctx, reject))

    return _phase_for_call_tool(run_single_or_dependent(ctx))


def _phase_for_call_tool(result: Dict[str, Any]) -> Dict[str, Any]:
    if result.get("action") == Action.ASK_USER.value:
        return with_phase(ConversationPhase.WAITING_SLOT, result)
    return with_phase(ConversationPhase.TOOL_RUNNING, result)
