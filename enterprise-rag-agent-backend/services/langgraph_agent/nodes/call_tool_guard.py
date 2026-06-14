# -*- coding: utf-8 -*-
"""call_tool 闸门与执行上下文（P0-4）。"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from services.dialogue_manager import dm_pending_raw
from services.guardrails.tool_guard import (
    COMPOSITE_ROUTE_INTENTS,
    check_tool_execution_allowed,
    is_executable_tool,
)
from services.intent.handlers import build_guard_route
from ..state import AgentState, Action

logger = logging.getLogger(__name__)


@dataclass
class CallToolContext:
    state: AgentState
    query: str
    session_id: str
    intent: str
    params: Dict[str, Any]
    history: List[dict]
    pending: Optional[Dict[str, Any]]
    guard_route: Dict[str, Any]


def build_call_tool_context(state: AgentState) -> CallToolContext:
    from services.session_history import get_dialogue_history
    import logging
    logger = logging.getLogger(__name__)

    session_id = state["session_id"]
    intent = state.get("intent", "") or ""
    slots = dict(state.get("slots") or {})
    logger.info(
        "[build_call_tool_context] state.slots=%r state.missing=%r",
        slots,
        state.get("missing"),
    )
    history = get_dialogue_history(session_id, state.get("history"))
    pending = dm_pending_raw(session_id)
    guard_route = build_guard_route(
        intent,
        slots,
        state.get("missing"),
        sub_tasks=state.get("sub_tasks") or [],
        route_transition=state.get("route_transition"),
    )
    return CallToolContext(
        state=state,
        query=state.get("query", "") or "",
        session_id=session_id,
        intent=intent,
        params=slots,
        history=history,
        pending=pending,
        guard_route=guard_route,
    )


RejectFn = Callable[[str, Optional[str]], Dict[str, Any]]


def make_reject_fn(ctx: CallToolContext) -> RejectFn:
    def _reject(reason: str, clarification: Optional[str] = None) -> Dict[str, Any]:
        from services.intent.rules_config import get_clarification_message
        from services.planning.replan import replan_guard_ask_user

        thought = clarification or get_clarification_message(ctx.query, reason)
        logger.info(
            "call_tool_guard_rejected",
            extra={"session_id": ctx.session_id, "reason": reason},
        )
        # 【刚性原则：guard 拒绝也必须写 pending】
        # 否则下一轮用户补充槽位后，pending_missing 仍是旧值，guard 再次阻塞
        missing = ctx.guard_route.get("missing") or []
        if missing and ctx.intent:
            from services.dialogue_manager import dm_enter
            dm_enter(
                ctx.session_id,
                ctx.intent,
                ctx.params,
                missing,
                reason="guard_reject",
            )
        return replan_guard_ask_user(thought)

    return _reject


def validate_entry_guard(ctx: CallToolContext, reject: RejectFn) -> Optional[Dict[str, Any]]:
    """单工具 intent 入口闸门；复合路由在子任务层校验。"""
    import logging
    _logger = logging.getLogger(__name__)

    intent = ctx.intent
    missing = ctx.guard_route.get("missing") or []
    pending = ctx.pending
    pending_intent = pending.get("intent") if pending else None
    is_pending = bool(pending_intent)

    _logger.info(
        "[validate_entry_guard] ENTRY | intent=%r | slots=%r | missing=%r | pending_intent=%r | is_pending=%r | query=%r",
        intent, ctx.params, missing, pending_intent, is_pending, ctx.query[:30],
    )

    if intent in COMPOSITE_ROUTE_INTENTS or intent in ("SEARCH", "LOW_CONFIDENCE", ""):
        _logger.info("[validate_entry_guard] PASS: composite/search intent")
        return None

    if not is_executable_tool(intent):
        _logger.info("[validate_entry_guard] REJECT: not executable tool")
        return reject("not_a_tool")

    ok, reason, clarification = check_tool_execution_allowed(
        ctx.query,
        ctx.guard_route,
        pending=ctx.pending,
        history=ctx.history,
    )

    _logger.info(
        "[validate_entry_guard] check_tool_execution_allowed result: ok=%r reason=%r clarification=%r",
        ok, reason, clarification,
    )

    if not ok:
        _logger.info("[validate_entry_guard] REJECT: %r", reason)
        return reject(reason or "unknown_tool", clarification)

    # Guard 放行
    _logger.info("[validate_entry_guard] PASS")
    return None


def validate_subtool(
    ctx: CallToolContext,
    reject: RejectFn,
    tool_name: str,
    shared_params: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    if not is_executable_tool(tool_name):
        return reject("not_a_tool")
    tool_route = {
        "intent": tool_name,
        "params": dict(shared_params),
        "missing": [],
    }
    ok, reason, clarification = check_tool_execution_allowed(
        ctx.query,
        tool_route,
        pending=ctx.pending,
        history=ctx.history,
    )
    if not ok:
        return reject(reason or "unknown_tool", clarification)
    return None
