# -*- coding: utf-8 -*-
"""
意图分类器（薄入口）

【两阶段路由 ind-7】
  阶段 A: dialogue_context.resolve_before_classify — pending / 续问 / vague
  阶段 B: 对 effective_query 做 split + classify_single/multi

核心规则分类见 `classify_core.py`；多轮 pending 见 `classifier_pending.py`。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from services.intent.models import IntentResult
from services.intent.rules_config import should_skip_split
from services.intent.splitter import split_query
from services.intent.classifier.rule_based import (
    TOOL_NAME_MAP,
    NAME_STOPWORDS,
    attendance_missing_fields,
    classify_multi,
    classify_single,
    determine_type,
    enrich_attendance_params,
    extract_date,
    extract_name,
    _low_confidence_result,
)

__all__ = [
    "TOOL_NAME_MAP",
    "NAME_STOPWORDS",
    "attendance_missing_fields",
    "classify_intent",
    "classify_multi",
    "classify_single",
    "determine_type",
    "enrich_attendance_params",
    "extract_bare_name",
    "extract_date",
    "extract_name",
    "advance_pending",
    "resolve_before_classify",
    "resolve_contextual_name_reply",
    "resolve_pending_intent",
    "resolve_pending_leave_submit",
    "resolve_pending_reimburse_submit",
]


def _classify_effective_query(
    effective_query: str,
    known_names: Optional[List[str]] = None,
) -> IntentResult:
    """阶段 B：仅对 effective_query 拆分与规则分类。"""
    if should_skip_split(effective_query):
        return classify_single(effective_query, known_names=known_names)

    parts = split_query(effective_query)
    if len(parts) == 1:
        return classify_single(parts[0], known_names=known_names)
    return classify_multi(parts, known_names=known_names)


def classify_intent(
    query: str,
    known_names: List[str] = None,
    history: Optional[List[dict]] = None,
    pending: Optional[Dict[str, Any]] = None,
    session_id: str = "",
) -> IntentResult:
    """
    意图分类入口。

    整句命中强 RAG Phrase 时不拆分，避免动作词与流程词被拆散后误路由。
    """
    from services.intent.dialogue_context import resolve_before_classify

    prep = resolve_before_classify(
        query, history=history, pending=pending, known_names=known_names, session_id=session_id
    )

    if prep.intent_result is not None:
        try:
            from services.intent_trace import infer_dm_resolved_by, trace_stage

            trace_stage(
                "dm_pre_classify",
                resolved_by=infer_dm_resolved_by(prep.intent_result)
                if prep.resolved_by == "pending"
                else prep.resolved_by,
                query_type=prep.intent_result.query_type.value,
                primary_intent=prep.intent_result.primary_intent,
            )
        except (OSError, RuntimeError) as exc:
            from services.intent_trace import trace_stage

            trace_stage("intent_trace_error", stage="dm_pre_classify", error=str(exc)[:200])
        return prep.intent_result

    result = _classify_effective_query(prep.effective_query, known_names=known_names)

    if prep.contextual_merged:
        result.reasoning = list(result.reasoning or []) + ["多轮续问: 承接制度语境"]
        slots = dict(result.slots or {})
        slots.update(prep.meta)
        result.slots = slots
        result.dialogue_resolved_by = "contextual_rag"
        result.route_source = "dialogue_context"
        result.route_transition = "contextual_rag"

    return result


from services.intent.dialogue_context import resolve_before_classify
from services.intent.pending_fsm import advance_pending
from services.intent.classifier_pending import (
    extract_bare_name,
    resolve_contextual_name_reply,
    resolve_pending_intent,
    resolve_pending_leave_submit,
    resolve_pending_reimburse_submit,
)
