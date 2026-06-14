# -*- coding: utf-8 -*-
"""Pending generic / clarify policy。"""
from __future__ import annotations

from typing import Optional

from services.slot_schema import apply_person_name, missing_includes_name, strip_name_fields
from services.intent.classifier.rule_based import classify_multi, classify_single
from services.intent.dialogue_preprocess import is_vague_query, merge_person_anchor_with_followup
from services.intent.person_name import EXACT_VAGUE_PHRASES, is_bare_person_name

from ..models import ConfidenceLevel, IntentResult, QueryType, RuleScore
from ..pending_models import PendingResolutionContext, PendingTransition, REASON_TEXT
from ..rules_config import should_skip_split
from ..splitter import split_query
from ..pending_router import build_pending_result


def transition_clarify_generic(ctx: PendingResolutionContext) -> Optional[IntentResult]:
    snap = ctx.snap
    anchor = snap.anchor
    q = ctx.stripped_query
    known_names = ctx.known_names

    anchor_is_vague = bool(anchor) and (
        anchor in EXACT_VAGUE_PHRASES
        or (is_vague_query(anchor, []) and not is_bare_person_name(anchor, known_names))
    )
    person_merge = merge_person_anchor_with_followup(anchor, q, known_names)
    if person_merge:
        combined = person_merge
    elif anchor_is_vague or not anchor:
        combined = q
    elif q and q != anchor:
        combined = f"{anchor}，{q}"
    else:
        combined = anchor
    if not combined:
        return None

    if anchor_is_vague or should_skip_split(combined):
        result = classify_single(combined, known_names=known_names)
    else:
        parts = split_query(combined)
        if len(parts) <= 1:
            result = classify_single(combined, known_names=known_names)
        else:
            result = classify_multi(parts, known_names=known_names)

    result.reasoning = list(result.reasoning or []) + [
        f"多轮补全: {REASON_TEXT[PendingTransition.CLARIFY_GENERIC]}"
    ]
    result.route_source = "pending_fsm"
    result.route_transition = PendingTransition.CLARIFY_GENERIC.value
    return result


def transition_collect_slots(
    ctx: PendingResolutionContext,
    *,
    resolve_name_from_reply,
    merge_leave_params_from_history,
    reimburse_missing_fields,
    ensure_leave_end_date,
    submit_leave_missing_fields,
    attach_anchor,
    match_reimburse_submit_intent,
    match_unscoped_submit_intent,
    pending_complete_confidence: float,
) -> Optional[IntentResult]:
    from services.slot_schema import apply_person_name, missing_includes_name, strip_name_fields

    query = ctx.query
    snap = ctx.snap
    history = ctx.history
    known_names = ctx.known_names
    intent = snap.intent
    if not intent:
        return None

    anchor = snap.anchor
    if intent == "submit_leave_approval" and match_reimburse_submit_intent(anchor):
        return None
    if intent == "submit_leave_approval" and match_unscoped_submit_intent(anchor):
        return None

    missing = list(snap.missing)
    if not missing_includes_name(missing):
        return None

    name = resolve_name_from_reply(query, history, known_names)
    if not name:
        return None

    slots_val = snap.slots
    params = dict(slots_val) if isinstance(slots_val, dict) else {}
    params.pop("_anchor_query", None)
    params = apply_person_name(params, name, intent)
    still = strip_name_fields(missing)

    if intent == "submit_leave_approval":
        if not match_unscoped_submit_intent(anchor):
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
        return build_pending_result(
            transition=PendingTransition.LEAVE_SLOTS,
            query_type=QueryType.TOOL_ACTION,
            primary_intent="submit_leave_approval",
            slots=params,
            missing=still,
            confidence=pending_complete_confidence,
        )

    if intent == "submit_reimbursement":
        still = strip_name_fields(reimburse_missing_fields(params))
        return build_pending_result(
            transition=PendingTransition.REIMBURSE_NAME,
            query_type=QueryType.TOOL_ACTION,
            primary_intent="submit_reimbursement",
            slots=params,
            missing=still,
            confidence=pending_complete_confidence,
        )

    return IntentResult(
        query_type=QueryType.TOOL_QUERY,
        primary_intent=intent,
        slots=params,
        missing=still,
        reasoning=[f"多轮补全: {intent}"],
        confidence=pending_complete_confidence,
        confidence_level=ConfidenceLevel.HIGH,
        rule_scores=RuleScore(),
    )
