# -*- coding: utf-8 -*-
"""
工具路由 / 执行 Guard（ind-11 实现单源）。

兼容：`services/intent/tool_route_guard.py` re-export 本模块。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from services.intent.handlers.leave_handler import is_leave_submit_request
from services.intent.llm_schema import EXECUTABLE_TOOLS, is_executable_tool, VALID_TOOLS
from services.intent.models import QueryType
from services.intent.rules_config import (
    get_clarification_message,
    has_leave_action_context,
    has_reimburse_action_context,
    is_reimbursement_context,
    match_reimburse_submit_intent,
    match_unscoped_submit_intent,
)
from services.intent.handlers import (
    COMPOSITE_ROUTE_INTENTS,
    WRITE_TOOLS,
    is_slot_fill_continuation_route,
    is_write_tool_ready,
    preserve_anchor,
    recover_write_tool_anchor,
    resolve_guard_context,
)

ASK_USER = "ASK_USER"

preserve_write_anchor = preserve_anchor
is_slot_fill_continuation = is_slot_fill_continuation_route


def resolve_tool_guard_context(
    query: str,
    route: Dict[str, Any],
    *,
    pending: Optional[Dict[str, Any]] = None,
    history: Optional[List[dict]] = None,
    explicit_context: Optional[str] = None,
) -> str:
    return resolve_guard_context(
        query,
        route,
        pending=pending,
        history=history,
        explicit_context=explicit_context,
    )


def validate_tool_invoke(
    query: str,
    tool: Optional[str],
    *,
    query_type: Optional[QueryType] = None,
    context: Optional[str] = None,
) -> Tuple[bool, Optional[str]]:
    if not tool or tool == "SEARCH":
        return False, "not_a_tool"
    if tool not in EXECUTABLE_TOOLS:
        return False, "unknown_tool"
    if tool in WRITE_TOOLS:
        ctx = (context or query or "").strip()
        if match_unscoped_submit_intent(query, context=ctx):
            return False, "unscoped_submit"
        if tool == "submit_leave_approval" and not (
            is_leave_submit_request(query)
            or has_leave_action_context(query, context=ctx)
            or (ctx and has_leave_action_context(ctx))
        ):
            return False, "no_leave_submit_context"
        if tool == "submit_reimbursement" and not (
            match_reimburse_submit_intent(query)
            or has_reimburse_action_context(query, context=ctx)
            or is_reimbursement_context(query)
            or match_reimburse_submit_intent(ctx)
            or has_reimburse_action_context(ctx, context=ctx)
            or is_reimbursement_context(ctx)
        ):
            return False, "no_reimburse_context"
    return True, None


def validate_route_payload(
    query: str,
    route: Dict[str, Any],
    *,
    context: Optional[str] = None,
    pending: Optional[Dict[str, Any]] = None,
    history: Optional[List[dict]] = None,
) -> Tuple[bool, Optional[str], Optional[str]]:
    import logging
    _logger = logging.getLogger(__name__)

    intent = route.get("intent") or ""
    slots = route.get("slots") or {}
    missing = route.get("missing") or []
    route_transition = route.get("route_transition")
    pending_intent = (pending or {}).get("intent") if pending else None
    pending_missing = (pending or {}).get("missing_fields") if pending else None

    # 从 route_transition 提取降级场景的 pending_intent
    if not pending_intent and route_transition and route_transition.startswith("pending_leave:"):
        pending_intent = route_transition.split(":", 1)[1]

    _logger.info(
        "[validate_route_payload] intent=%r | slots=%r | missing=%r | pending_intent=%r | pending_missing=%r",
        intent, slots, missing, pending_intent, pending_missing,
    )

    if intent in ("SEARCH", "LOW_CONFIDENCE", ""):
        _logger.info("[validate_route_payload] PASS: SEARCH/LOW_CONFIDENCE/empty")
        return True, None, None

    slot_fill_continuation = is_slot_fill_continuation(route)
    _logger.info("[validate_route_payload] is_slot_fill_continuation=%r", slot_fill_continuation)
    if slot_fill_continuation:
        # 补槽续接时：若有 pending 且有 missing → 追问，不放行
        if missing and pending_intent == intent:
            _logger.info(
                "[validate_route_payload] BLOCK: slot_fill_continuation but missing=%r and pending_intent=%r == intent",
                missing, pending_intent,
            )
            return False, "missing_slots", f"请补充以下信息：{', '.join(missing)}"
        _logger.info("[validate_route_payload] PASS: slot_fill_continuation (no pending block)")
        return True, None, None

    write_ready = is_write_tool_ready(route)
    _logger.info("[validate_route_payload] is_write_tool_ready=%r", write_ready)
    if write_ready:
        _logger.info("[validate_route_payload] PASS: write tool ready")
        return True, None, None

    guard_ctx = resolve_tool_guard_context(
        query, route, pending=pending, history=history, explicit_context=context
    )
    _logger.info("[validate_route_payload] guard_ctx=%r", guard_ctx[:50] if guard_ctx else None)

    if intent in COMPOSITE_ROUTE_INTENTS:
        for st in route.get("sub_tasks") or []:
            if st.get("route") != "tool":
                continue
            tool = st.get("tool_name")
            ok, reason = validate_tool_invoke(query, tool, context=guard_ctx)
            if not ok:
                _logger.info("[validate_route_payload] REJECT composite: tool=%r reason=%r", tool, reason)
                return False, reason, get_clarification_message(query, reason)
        _logger.info("[validate_route_payload] PASS: composite intents validated")
        return True, None, None

    ok, reason = validate_tool_invoke(query, intent, context=guard_ctx)
    if not ok:
        _logger.info("[validate_route_payload] REJECT: intent=%r reason=%r", intent, reason)
        return False, reason, get_clarification_message(query, reason)

    _logger.info("[validate_route_payload] PASS: validated")
    return True, None, None


def check_tool_execution_allowed(
    query: str,
    route: Dict[str, Any],
    *,
    context: Optional[str] = None,
    pending: Optional[Dict[str, Any]] = None,
    history: Optional[List[dict]] = None,
) -> Tuple[bool, Optional[str], Optional[str]]:
    return validate_route_payload(
        query, route, context=context, pending=pending, history=history
    )


def block_route_to_clarify(
    route: Dict[str, Any],
    query: str,
    reason: Optional[str],
    clarification: Optional[str] = None,
) -> Dict[str, Any]:
    """仅改写 route_intent；action/thought 由 Planner（plan_from_intent）产出。"""
    blocked = dict(route)
    blocked["intent"] = "LOW_CONFIDENCE"
    slots = dict(route.get("slots") or {})
    missing = list(route.get("missing") or [])
    blocked["slots"] = slots
    blocked["missing"] = missing
    blocked["params"] = dict(slots)
    blocked["missing_fields"] = list(missing)
    return blocked
