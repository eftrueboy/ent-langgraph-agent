# -*- coding: utf-8 -*-
"""
意图分类器 — 多轮 pending 续接（薄封装，ind-8）。

实现已收敛至 `pending_fsm.py`；本模块保留旧 import 路径。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .models import IntentResult
from .pending_models import PendingResolutionContext, PendingSnapshot, PendingTransition
from .pending_fsm import (
    advance_pending,
    merge_leave_params_from_history,
    resolve_name_from_reply,
    resume_from_history_name,
    synthesize_pending_from_history,
    _transition_clarify_generic,
    _transition_leave,
    _transition_reimburse,
)
from .person_name import extract_bare_name

# 主入口别名
resolve_pending_intent = advance_pending
synthesize_pending_from_name_reply = synthesize_pending_from_history
resolve_contextual_name_reply = resume_from_history_name


def resolve_pending_clarify_generic(
    query: str,
    pending: Dict[str, Any],
    history: Optional[List[dict]] = None,
    known_names: Optional[List[str]] = None,
) -> Optional[IntentResult]:
    snap = PendingSnapshot.from_raw(pending)
    if snap is None or not snap.is_clarify_generic:
        return None
    return _transition_clarify_generic(
        PendingResolutionContext(query=query, snap=snap, history=list(history or []), known_names=known_names)
    )


def resolve_pending_leave_submit(
    query: str,
    pending: Dict[str, Any],
    history: Optional[List[dict]] = None,
    known_names: Optional[List[str]] = None,
) -> Optional[IntentResult]:
    snap = PendingSnapshot.from_raw(pending)
    if snap is None or snap.intent != "submit_leave_approval":
        return None
    return _transition_leave(
        PendingResolutionContext(query=query, snap=snap, history=list(history or []), known_names=known_names)
    )


def resolve_pending_reimburse_submit(
    query: str,
    pending: Dict[str, Any],
    history: Optional[List[dict]] = None,
    known_names: Optional[List[str]] = None,
) -> Optional[IntentResult]:
    snap = PendingSnapshot.from_raw(pending)
    if snap is None or snap.intent != "submit_reimbursement":
        return None
    return _transition_reimburse(
        PendingResolutionContext(query=query, snap=snap, history=list(history or []), known_names=known_names)
    )


def merge_contextual_rag_query(query: str, history: Optional[List[dict]]) -> str:
    from .dialogue_context import merge_contextual_rag_query as _merge

    return _merge(query, history)


def resolve_contextual_rag_followup(
    query: str,
    history: Optional[List[dict]],
) -> Optional[IntentResult]:
    from .dialogue_context import (
        is_contextual_rag_followup,
        merge_contextual_rag_query as merge_rag,
    )
    from services.intent.classifier.rule_based import classify_single

    if not is_contextual_rag_followup(query, history):
        return None
    combined = merge_rag(query, history)
    result = classify_single(combined)
    result.reasoning = list(result.reasoning or []) + ["多轮续问: 承接制度语境"]
    slots = dict(result.slots or {})
    slots["_contextual_query"] = combined
    result.slots = slots
    return result


__all__ = [
    "PendingSnapshot",
    "PendingTransition",
    "advance_pending",
    "extract_bare_name",
    "merge_contextual_rag_query",
    "merge_leave_params_from_history",
    "resolve_contextual_name_reply",
    "resolve_contextual_rag_followup",
    "resolve_name_from_reply",
    "resolve_pending_clarify_generic",
    "resolve_pending_intent",
    "resolve_pending_leave_submit",
    "resolve_pending_reimburse_submit",
    "resume_from_history_name",
    "synthesize_pending_from_history",
    "synthesize_pending_from_name_reply",
]
