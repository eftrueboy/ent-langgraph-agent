# -*- coding: utf-8 -*-
"""
槽位补全（S3）：唯一补槽出口 ``apply_slot_filling_to_route``（Planner 路由后）。

图节点 ``slot_filling`` 已移除（2026-06 P1-2 重构）；槽位补全在
``planner_node`` → ``plan_route_and_action`` → ``apply_slot_filling_to_route`` 唯一执行。
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from services.intent.models import IntentResult


def _try_fill_slots(
    route_intent: str,
    params: Dict[str, Any],
    missing_fields: List[str],
) -> Tuple[Dict[str, Any], List[str]]:
    """按 route_intent 推断缺参默认值（单源逻辑）。"""
    from tools.tool_schema import TOOL_SCHEMAS
    from services.langgraph_agent.nodes._helpers import try_fill_missing

    if route_intent == "MULTI_TOOL" and missing_fields:
        return try_fill_missing("query_employee_info", dict(params), list(missing_fields))
    if route_intent in TOOL_SCHEMAS and missing_fields:
        return try_fill_missing(route_intent, dict(params), list(missing_fields))
    return dict(params), list(missing_fields)


def apply_slot_filling_to_route(route: Dict[str, Any]) -> Dict[str, Any]:
    """
    对 route_from_intent 产出做槽位推断，不触发 dm_enter。

    Returns:
        更新后的 route dict，含 ``slot_fill_applied: True``。
    """
    import logging
    _logger = logging.getLogger(__name__)

    out = dict(route)
    intent = out.get("intent") or ""
    params, missing = _try_fill_slots(
        intent,
        dict(out.get("slots") or {}),
        list(out.get("missing") or []),
    )
    _logger.info(
        "[apply_slot_filling_to_route] intent=%r | before: slots=%r missing=%r | after: slots=%r missing=%r",
        intent, out.get("slots"), out.get("missing"), params, missing,
    )
    out["slots"] = params
    out["missing"] = missing
    out["slot_fill_applied"] = True
    return out


def route_and_fill_slots(
    intent_result: IntentResult,
    conf_meta: Dict[str, Any],
    *,
    query: str,
    session_id: str = "",
    history: List[dict] | None = None,
    pending: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """route_from_intent + apply_slot_filling_to_route（评估/脚本）。"""
    from services.planning.plan_from_intent import route_from_intent

    routed = route_from_intent(
        intent_result,
        conf_meta,
        query=query,
        session_id=session_id,
        history=history,
        pending=pending,
        record_trace=False,
    )
    return apply_slot_filling_to_route(routed)


def merge_route_into_agent_patch(route: Dict[str, Any]) -> Dict[str, Any]:
    """将路由+槽位字段写入 AgentState 增量（Planner 节点产出）。"""
    keys = (
        "intent",
        "slots",
        "missing",
        "sub_tasks",
        "rag_tasks",
        "execution_mode",
        "dag",
        "execution_layers",
        "query_type",
        "primary_intent",
        "confidence",
        "confidence_level",
        "confidence_resolved_by",
        "reasoning",
        "degraded_code",
        "slot_fill_applied",
        "route_transition",
        "route_source",
    )
    patch: Dict[str, Any] = {k: route[k] for k in keys if k in route}
    patch["slot_fill_applied"] = route.get("slot_fill_applied", True)
    return patch
