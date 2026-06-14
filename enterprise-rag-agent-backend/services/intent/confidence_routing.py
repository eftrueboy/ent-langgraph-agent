# -*- coding: utf-8 -*-
"""
置信度闭环：根据 confidence_level 升级/兜底意图分类结果
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .models import IntentResult, QueryType, ConfidenceLevel
from .embedding_fallback import resolve_with_embedding
from .llm_arbitration import arbitrate_with_llm
from .pending_fsm import PendingTransition

# pending_fsm 产出、应走 rules:contextual_fill 的 transition
_PENDING_FILL_TRANSITIONS = frozenset({
    PendingTransition.LEAVE_NAME.value,
    PendingTransition.LEAVE_MERGE.value,
    PendingTransition.LEAVE_SLOTS.value,
    PendingTransition.REIMBURSE_NAME.value,
    PendingTransition.REIMBURSE_DAG.value,
    PendingTransition.REIMBURSE_SLOTS.value,
})

# 写工具（请假/报销）走 contextual_fill 的补充 transition
# （补充：旧版 route_transition 未被设置但 pending_fsm 已处理的情形）
_WRITE_TOOL_CONTEXTUAL_FILL = frozenset({
    "leave_slots_filled",
    "reimburse_slots_filled",
    "leave_name_filled",
    "reimburse_name_filled",
    "leave_merged",
    "reimburse_merged",
})


def _is_contextual_fill(intent_result) -> bool:
    """判断是否应走 contextual_fill 路径。"""
    # 申请类型回复（dialogue_context 直接处理）
    if intent_result.dialogue_resolved_by == "application_type_response":
        return True
    # 写工具 + pending_fsm transition
    if intent_result.route_source == "pending_fsm" and intent_result.route_transition in _PENDING_FILL_TRANSITIONS:
        return True
    # 写工具 + 补充 transition
    if (
        intent_result.query_type == QueryType.TOOL_ACTION
        and intent_result.primary_intent in ("submit_leave_approval", "submit_reimbursement")
        and intent_result.route_transition in _WRITE_TOOL_CONTEXTUAL_FILL
    ):
        return True
    return False


def apply_confidence_routing(
    intent_result: IntentResult,
    query: str,
    history: Optional[List[dict]] = None,
) -> Tuple[IntentResult, Dict[str, Any]]:
    """
    按置信度等级处理意图结果。

    - HIGH: 保持规则分类
    - MEDIUM: Embedding 语义兜底（可能覆盖路由）
    - LOW: Planner LLM 仲裁（可能 ASK_USER / 覆盖路由）

    Returns:
        (处理后的 IntentResult, 写入 AgentState 的置信度元数据)
    """
    import logging
    logger = logging.getLogger(__name__)
    logger.info(
        "[apply_confidence_routing] slots=%r missing=%r route_transition=%r query_type=%r",
        intent_result.slots,
        intent_result.missing,
        getattr(intent_result.route_transition, 'value', intent_result.route_transition),
        intent_result.query_type,
    )
    meta: Dict[str, Any] = {
        "confidence": intent_result.confidence,
        "confidence_level": intent_result.confidence_level.value,
        "confidence_resolved_by": "rules",
    }

    if intent_result.query_type == QueryType.LOW_CONFIDENCE:
        if intent_result.dialogue_resolved_by == "vague":
            meta["confidence_resolved_by"] = "rules:clarify"
        elif intent_result.route_transition == "vague":
            meta["confidence_resolved_by"] = "rules:clarify"
        else:
            meta["confidence_resolved_by"] = "rules:clarify"
        return intent_result, meta

    if intent_result.query_type == QueryType.DEPENDENT_TASKS:
        meta["confidence_resolved_by"] = "rules:dependent_tasks"
        return intent_result, meta

    if intent_result.primary_intent == "HYBRID":
        meta["confidence_resolved_by"] = "rules:hybrid"
        return intent_result, meta

    if _is_contextual_fill(intent_result):
        meta["confidence_resolved_by"] = "rules:contextual_fill"
        return intent_result, meta

    if intent_result.route_transition == PendingTransition.CLARIFY_GENERIC.value:
        if intent_result.query_type == QueryType.TOOL_QUERY and intent_result.primary_intent:
            meta["confidence_resolved_by"] = "rules:clarify_resume"
            return intent_result, meta

    if intent_result.dialogue_resolved_by == "contextual_rag" or intent_result.route_transition == "contextual_rag":
        meta["confidence_resolved_by"] = "rules:contextual_rag"
        return intent_result, meta

    if intent_result.confidence_level == ConfidenceLevel.HIGH:
        return intent_result, meta

    if intent_result.confidence_level == ConfidenceLevel.MEDIUM:
        updated, note, emb_meta = resolve_with_embedding(query, intent_result)
        meta["confidence_resolved_by"] = note
        meta.update(emb_meta)
        if emb_meta.get("degraded_code"):
            meta["degraded_code"] = emb_meta["degraded_code"]
        return updated, meta

    updated, action, thought, note, llm_meta = arbitrate_with_llm(
        query, intent_result, history
    )
    meta["confidence_resolved_by"] = note
    meta.update(llm_meta)
    if llm_meta.get("degraded_code"):
        meta["degraded_code"] = llm_meta["degraded_code"]
    llm_clarify = llm_meta.get("llm_clarify") or ""
    if llm_clarify.strip():
        meta["clarify_thought"] = llm_clarify
        meta["clarify_reason"] = "llm_arbitration"
        meta["clarify_source"] = note
    return updated, meta
