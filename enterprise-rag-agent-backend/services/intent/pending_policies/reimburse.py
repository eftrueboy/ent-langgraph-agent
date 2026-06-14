# -*- coding: utf-8 -*-
"""Pending reimburse policy。"""
from __future__ import annotations

from typing import Optional

from ..models import IntentResult, QueryType
from ..pending_models import PendingResolutionContext, PendingTransition, PendingSnapshot


def recover_reimburse_anchor(
    snap: PendingSnapshot,
    history: Optional[list[dict]],
    *,
    match_reimburse_submit_intent,
) -> str:
    anchor = snap.anchor
    if not anchor and history:
        for msg in history:
            if msg.get("role") != "user":
                continue
            content = (msg.get("content") or "").strip()
            if content and match_reimburse_submit_intent(content):
                return content
    return anchor


def transition_reimburse(
    ctx: PendingResolutionContext,
    *,
    resolve_name_from_reply,
    reimburse_missing_fields,
    parse_reimburse_params,
    merge_reimburse_params_from_history,
    attach_anchor,
    match_reimburse_submit_intent,
    clarification_from_handler,
    build_result,
    split_query,
) -> Optional[IntentResult]:
    from services.slot_schema import apply_person_name, missing_includes_name, strip_name_fields
    from services.intent.classifier.rule_based import classify_multi
    from services.intent.rules_config.split_rules import has_weak_split_separator

    query = ctx.query
    snap = ctx.snap
    history = ctx.history
    known_names = ctx.known_names
    session_id = ctx.session_id

    missing = list(snap.missing)

    if missing_includes_name(missing):
        name = resolve_name_from_reply(query, history, known_names)
        if not name:
            return None

        anchor = recover_reimburse_anchor(
            snap,
            history,
            match_reimburse_submit_intent=match_reimburse_submit_intent,
        )
        slots_val = snap.slots
        params = dict(slots_val) if isinstance(slots_val, dict) else {}
        params.pop("_anchor_query", None)
        params = apply_person_name(params, name, "submit_reimbursement")
        params = attach_anchor(
            params,
            pending={"slots": params, "state": snap.state, "intent": snap.intent, "missing": missing},
            history=history,
        )

        if anchor and match_reimburse_submit_intent(anchor):
            if has_weak_split_separator(anchor):
                parts = split_query(anchor)
            else:
                parts = [anchor.strip()] if anchor.strip() else []

            if len(parts) > 1:
                names = list(known_names or [])
                if name not in names:
                    names.append(name)
                dag_result = classify_multi(parts, known_names=names)
                sub_tasks = dag_result.sub_tasks or []
                for st in sub_tasks:
                    if st.tool_name == "submit_reimbursement":
                        st.params = apply_person_name(
                            st.params, name, "submit_reimbursement", intent_layer=True
                        )
                if any(st.route == "rag" for st in sub_tasks) and any(
                    st.tool_name == "submit_reimbursement" for st in sub_tasks
                ):
                    return build_result(
                        transition=PendingTransition.REIMBURSE_DAG,
                        query_type=QueryType.DEPENDENT_TASKS,
                        primary_intent=None,
                        slots=params,
                        missing=[],
                        sub_tasks=sub_tasks,
                    )

        still = strip_name_fields(reimburse_missing_fields(params))
        intent = "submit_reimbursement"
        if still:
            clarification_from_handler(intent, params, still, session_id, anchor_fallback=query)
            return build_result(
                transition=PendingTransition.REIMBURSE_SLOTS,
                query_type=QueryType.TOOL_ACTION,
                primary_intent=intent,
                slots=params,
                missing=still,
            )
        return build_result(
            transition=PendingTransition.REIMBURSE_COMPLETE,
            query_type=QueryType.TOOL_ACTION,
            primary_intent=intent,
            slots=params,
            missing=[],
        )

    if missing and not missing_includes_name(missing):
        slots_val = snap.slots
        params = dict(slots_val) if isinstance(slots_val, dict) else {}
        params.update(parse_reimburse_params(query))
        params = merge_reimburse_params_from_history(params, history)
        params = attach_anchor(
            params,
            pending={"slots": params, "state": snap.state, "intent": snap.intent, "missing": missing},
            history=history,
        )
        still = reimburse_missing_fields(params)
        intent = "submit_reimbursement"
        if still:
            clarification_from_handler(intent, params, still, session_id, anchor_fallback=query)
            return build_result(
                transition=PendingTransition.REIMBURSE_SLOTS,
                query_type=QueryType.TOOL_ACTION,
                primary_intent=intent,
                slots=params,
                missing=still,
            )
        return build_result(
            transition=PendingTransition.REIMBURSE_COMPLETE,
            query_type=QueryType.TOOL_ACTION,
            primary_intent=intent,
            slots=params,
            missing=[],
        )

    return None
