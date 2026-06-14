# -*- coding: utf-8 -*-
"""意图分类节点（理解层：不含 route/action 决策）。"""
import logging
from typing import Dict, Any

from services.dialogue_manager import dm_pending_raw
from services.intent import classify_intent, apply_confidence_routing
from services.planning import intent_result_to_understanding_state
from ..conversation_phase import ConversationPhase, with_phase
from ..state import AgentState

logger = logging.getLogger(__name__)


def intent_classifier_node(state: AgentState) -> Dict[str, Any]:
    """意图理解节点：classify + confidence → 写入理解层 state。"""
    from utils.log_sanitize import sanitize_query_for_log

    logger.info(
        "intent_classifier_started",
        extra={
            "session_id": state.get("session_id"),
            "query": sanitize_query_for_log(state["query"]),
        },
    )

    try:
        query = state["query"]
        session_id = state["session_id"]

        from services.session_history import get_dialogue_history

        history = get_dialogue_history(session_id, state.get("history"))
        pending = dm_pending_raw(session_id)
        if history:
            logger.info(
                "intent_classifier_history_loaded",
                extra={"session_id": session_id, "history_count": len(history)},
            )

        intent_result = classify_intent(
            query,
            history=history,
            pending=pending,
            session_id=session_id,
        )

        logger.info(
            "intent_classifier_classified",
            extra={
                "session_id": session_id,
                "query_type": intent_result.query_type.value,
                "primary_intent": intent_result.primary_intent,
                "confidence_level": intent_result.confidence_level.value,
                "confidence": intent_result.confidence,
                "sub_task_count": len(intent_result.sub_tasks),
            },
        )

        intent_result, conf_meta = apply_confidence_routing(
            intent_result, query, history
        )
        logger.info(
            "intent_classifier_confidence_routed",
            extra={
                "session_id": session_id,
                "resolved_by": conf_meta.get("confidence_resolved_by"),
                "route_transition": conf_meta.get("route_transition"),
                "slots": intent_result.slots,
                "missing": list(intent_result.missing),
            },
        )

        patch = intent_result_to_understanding_state(intent_result, conf_meta)
        logger.info(
            "intent_classifier_OUTPUT",
            extra={
                "session_id": session_id,
                "primary_intent": patch.get("primary_intent"),
                "slots": patch.get("slots"),
                "missing": patch.get("missing"),
                "confidence": patch.get("confidence"),
                "query_type": patch.get("query_type"),
                "understanding_keys": list(patch.get("understanding", {}).keys()) if patch.get("understanding") else [],
                "plan_context_keys": list((patch.get("plan_context") or {}).keys()),
            },
        )

        return with_phase(
            ConversationPhase.UNDERSTANDING,
            patch,
        )

    except (RuntimeError, ValueError, TypeError, KeyError, AttributeError) as exc:
        logger.exception(
            "intent_classifier_failed",
            extra={
                "session_id": state.get("session_id"),
                "error_type": type(exc).__name__,
                "error": str(exc)[:200],
            },
        )
        raise
