# -*- coding: utf-8 -*-
"""Pending leave policy。"""
from __future__ import annotations

from typing import Optional

from ..models import IntentResult, QueryType
from ..pending_models import PendingResolutionContext, PendingTransition


def transition_leave(
    ctx: PendingResolutionContext,
    *,
    resolve_name_from_reply,
    merge_leave_params_from_history,
    ensure_leave_end_date,
    submit_leave_missing_fields,
    attach_anchor,
    match_reimburse_submit_intent,
    match_unscoped_submit_intent,
    is_leave_submit_request,
    parse_leave_submit_params,
    build_result,
    pending_complete_confidence: float,
) -> Optional[IntentResult]:
    from services.slot_schema import apply_person_name, missing_includes_name, strip_name_fields

    query = ctx.query
    snap = ctx.snap
    history = ctx.history
    known_names = ctx.known_names
    anchor = snap.anchor
    if match_reimburse_submit_intent(anchor):
        return None
    if match_unscoped_submit_intent(anchor):
        return None

    slots_val = snap.slots
    params = dict(slots_val) if isinstance(slots_val, dict) else {}
    missing = list(snap.missing)

    if missing_includes_name(missing):
        name = resolve_name_from_reply(query, history, known_names)
        if name:
            work = dict(params)
            work.pop("_anchor_query", None)
            work = apply_person_name(work, name, "submit_leave_approval")
            if not match_unscoped_submit_intent(anchor):
                work = merge_leave_params_from_history(
                    work, history, anchor_query=anchor
                )
            work = ensure_leave_end_date(work)
            still = strip_name_fields(submit_leave_missing_fields(work))
            work = attach_anchor(
                work,
                pending={"slots": params, "state": snap.state, "intent": snap.intent, "missing": missing},
                history=history,
            )
            return build_result(
                transition=PendingTransition.LEAVE_NAME,
                query_type=QueryType.TOOL_ACTION,
                primary_intent="submit_leave_approval",
                slots=work,
                missing=still,
            )

    params.pop("_anchor_query", None)

    if params.get("days") and params.get("leave_type") and params.get("start_date"):
        if missing_includes_name(missing):
            name = resolve_name_from_reply(query, history, known_names)
            if name:
                params = apply_person_name(params, name, "submit_leave_approval")
                params = merge_leave_params_from_history(
                    params, history, anchor_query=anchor
                )
                params = ensure_leave_end_date(params)
                still = strip_name_fields(submit_leave_missing_fields(params))
                params = attach_anchor(
                    params,
                    pending={"slots": params, "state": snap.state, "intent": snap.intent, "missing": missing},
                    history=history,
                )
                return build_result(
                    transition=PendingTransition.LEAVE_NAME,
                    query_type=QueryType.TOOL_ACTION,
                    primary_intent="submit_leave_approval",
                    slots=params,
                    missing=still,
                )

    combined = (
        f"{anchor}，{query}".strip("，")
        if anchor and not is_leave_submit_request(query)
        else query
    )
    parsed = parse_leave_submit_params(combined)
    # "2" 等纯数字应视为 days 回复，而非无效输入
    if not is_leave_submit_request(combined) and not parsed and not query.strip().isdigit():
        return None
    if not parsed:
        # 纯数字回复（如"2"）→ 视为 days
        parsed = {"days": int(query.strip())}
    params.update(parsed)
    params = ensure_leave_end_date(params)
    missing = submit_leave_missing_fields(params)
    params = attach_anchor(
        params,
        pending={"slots": params, "state": snap.state, "intent": snap.intent, "missing": missing},
        history=history,
    )
    return build_result(
        transition=PendingTransition.LEAVE_MERGE,
        query_type=QueryType.TOOL_ACTION,
        primary_intent="submit_leave_approval",
        slots=params,
        missing=missing,
        confidence=pending_complete_confidence,
    )
