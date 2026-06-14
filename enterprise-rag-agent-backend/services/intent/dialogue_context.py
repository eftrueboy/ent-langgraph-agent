# -*- coding: utf-8 -*-
"""
对话预处理（意图路由阶段 A，ind-7 / ind-9）。

【两阶段模型】
  A. resolve_before_classify — pending / 续问 / vague → effective_query 或 IntentResult
  B. classify_intent 后半 — 仅对 effective_query 做 split + determine_type

续问/模糊/anchor 合并见同目录 `dialogue_preprocess.py`（原 vague_query 实现）。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .dialogue_preprocess import (
    is_contextual_follow_up,
    is_name_response,
    is_vague_query,
    is_application_type_response,
    detect_application_type,
)
from .models import IntentResult

logger = logging.getLogger(__name__)


@dataclass
class DialoguePreprocessResult:
    """阶段 A 输出。"""

    raw_query: str
    effective_query: str
    intent_result: Optional[IntentResult] = None
    resolved_by: str = "none"
    contextual_merged: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)


def _tag_dialogue_result(
    result: IntentResult,
    *,
    resolved_by: str,
    route_source: str = "dialogue_context",
    route_transition: Optional[str] = None,
) -> IntentResult:
    result.dialogue_resolved_by = resolved_by
    result.route_source = route_source
    if route_transition:
        result.route_transition = route_transition
    return result


def _last_user_text(history: List[dict]) -> str:
    for msg in reversed(history):
        if msg.get("role") == "user":
            return (msg.get("content") or "").strip()
    return ""


def merge_contextual_rag_query(query: str, history: Optional[List[dict]]) -> str:
    """制度类多轮续问：合并上一轮用户主题与本轮短问。"""
    last_user = _last_user_text(history or [])
    q = (query or "").strip()
    if last_user and last_user != q:
        from .person_name import normalize_short_query

        tail = normalize_short_query(q)
        return f"{last_user}，{tail}" if tail else last_user
    return q


def is_contextual_rag_followup(query: str, history: Optional[List[dict]]) -> bool:
    """是否应把本轮与上轮用户问句合并后再做规则分类（RAG-02「放假呢？」）。"""
    if not history:
        return False
    from .person_name import has_domain_hint

    if not is_contextual_follow_up(query, history):
        return False
    if is_name_response(query, history):
        return False
    if not has_domain_hint(query):
        return False

    combined = merge_contextual_rag_query(query, history)
    from services.intent.classifier.rule_based import classify_single
    from .models import QueryType

    probe = classify_single(combined)
    return probe.query_type == QueryType.RAG_QUERY


def resolve_before_classify(
    query: str,
    history: Optional[List[dict]] = None,
    pending: Optional[Dict[str, Any]] = None,
    known_names: Optional[List[str]] = None,
    session_id: str = "",
) -> DialoguePreprocessResult:
    """
    阶段 A 统一入口。

    顺序（不可打乱）:
      1. pending 续接（transition handler 返回 IntentResult）
      2. history 姓名补槽
      3. 制度语境续问 → 合并 effective_query
      4. 模糊句 → LOW
      5. 默认 raw_query
    """
    from .pending_fsm import advance_pending, resume_from_history_name
    from .classifier.rule_based import _low_confidence_result

    history = history or []
    raw = (query or "").strip()

    # 【新增】申请类型回复优先检测（第1步）
    if is_application_type_response(query, history):
        from .pending_router import build_pending_result
        from .pending_models import PendingTransition
        from .models import QueryType

        app_type = detect_application_type(query)
        if app_type == "leave":
            logger.info(
                "dialogue_resolved",
                extra={"resolved_by": "application_type_response", "app_type": app_type},
            )
            result = build_pending_result(
                transition=PendingTransition.LEAVE_SLOTS,
                query_type=QueryType.TOOL_ACTION,
                primary_intent="submit_leave_approval",
                slots={},
                missing=["leave_type", "start_date", "days", "name"],
                confidence=0.95,
            )
            _tag_dialogue_result(result, resolved_by="application_type_response")
            return DialoguePreprocessResult(
                raw_query=raw,
                effective_query=raw,
                intent_result=result,
                resolved_by="application_type_response",
            )
        elif app_type == "reimburse":
            logger.info(
                "dialogue_resolved",
                extra={"resolved_by": "application_type_response", "app_type": app_type},
            )
            # 【修复】提取实际报销参数（费用类型、金额等）
            from .handlers.reimburse_handler import parse_reimburse_params, _extract_reimburse_name
            extracted_slots = parse_reimburse_params(raw)
            # 尝试提取姓名
            person_name = _extract_reimburse_name(raw)
            if person_name:
                extracted_slots["employee_name"] = person_name
            if not extracted_slots:
                extracted_slots = {}
            # 【修复】根据已提取的参数计算缺失字段（reason 是可选的，不列入缺失）
            all_missing = []
            for field in ["amount", "name"]:
                if field not in extracted_slots:
                    all_missing.append(field)
            result = build_pending_result(
                transition=PendingTransition.REIMBURSE_SLOTS,
                query_type=QueryType.TOOL_ACTION,
                primary_intent="submit_reimbursement",
                slots=extracted_slots,
                missing=all_missing,
                confidence=0.95,
            )
            _tag_dialogue_result(result, resolved_by="application_type_response")
            return DialoguePreprocessResult(
                raw_query=raw,
                effective_query=raw,
                intent_result=result,
                resolved_by="application_type_response",
            )

    pending_result = advance_pending(
        query, pending, history=history, known_names=known_names, session_id=session_id
    )
    if pending_result is not None:
        _tag_dialogue_result(
            pending_result,
            resolved_by="pending",
            route_source="pending_fsm",
        )
        return DialoguePreprocessResult(
            raw_query=raw,
            effective_query=raw,
            intent_result=pending_result,
            resolved_by="pending",
        )

    contextual = resume_from_history_name(query, history, known_names)
    if contextual is not None:
        logger.info("dialogue_resolved", extra={"resolved_by": "name_reply"})
        _tag_dialogue_result(
            contextual,
            resolved_by="name_reply",
            route_source="pending_fsm",
        )
        return DialoguePreprocessResult(
            raw_query=raw,
            effective_query=raw,
            intent_result=contextual,
            resolved_by="name_reply",
        )

    if is_contextual_rag_followup(query, history):
        combined = merge_contextual_rag_query(query, history)
        logger.info(
            "dialogue_resolved",
            extra={"resolved_by": "contextual_rag", "effective_query": combined[:40]},
        )
        return DialoguePreprocessResult(
            raw_query=raw,
            effective_query=combined,
            contextual_merged=True,
            resolved_by="contextual_rag",
            meta={"_contextual_query": combined},
        )

    try:
        if is_vague_query(query, history):
            logger.info("dialogue_resolved", extra={"resolved_by": "vague"})
            vague_result = _low_confidence_result(query, "vague")
            _tag_dialogue_result(
                vague_result,
                resolved_by="vague",
                route_transition="vague",
            )
            return DialoguePreprocessResult(
                raw_query=raw,
                effective_query=raw,
                intent_result=vague_result,
                resolved_by="vague",
            )
    except (ValueError, TypeError, AttributeError, RuntimeError) as exc:
        from services.intent_trace import trace_stage

        logger.warning(
            "dialogue_preprocess_failed",
            extra={"error_type": type(exc).__name__, "error": str(exc)[:200]},
        )
        trace_stage("intent_trace_error", stage="dialogue_preprocess", error=str(exc)[:200])

    return DialoguePreprocessResult(
        raw_query=raw,
        effective_query=raw,
        resolved_by="none",
    )


# 阶段 A 对外 re-export（替代直接 import vague_query）
__all__ = [
    "DialoguePreprocessResult",
    "is_contextual_follow_up",
    "is_contextual_rag_followup",
    "is_name_response",
    "is_vague_query",
    "is_application_type_response",
    "detect_application_type",
    "merge_contextual_rag_query",
    "resolve_before_classify",
]
