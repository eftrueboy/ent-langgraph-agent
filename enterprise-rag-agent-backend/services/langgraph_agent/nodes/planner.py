# -*- coding: utf-8 -*-
"""Planner / 询问用户节点（决策层：路由 + 唯一 action 产出点）。"""
import logging
from typing import Dict, Any

from services.dialogue_manager import dm_pending_raw
from services.planning import (
    plan_route_and_action,
    understanding_to_intent_result,
)
from ..conversation_phase import ConversationPhase, with_phase
from ..state import AgentState

logger = logging.getLogger(__name__)


def planner_node(state: AgentState) -> Dict[str, Any]:
    """Planner：route_from_intent + action。"""
    logger.info(
        "planner_IN",
        extra={
            "session_id": state.get("session_id"),
            "query": (state.get("query") or "")[:50],
            "primary_intent": state.get("primary_intent"),
            "intent": state.get("intent"),
            "slots": state.get("slots"),
            "missing": state.get("missing"),
            "pending_intent": state.get("pending_intent"),
            "pending_params_keys": list((state.get("pending_params") or {}).keys()),
            "pending_missing": state.get("pending_missing"),
            "confidence": state.get("confidence"),
            "confidence_level": state.get("confidence_level"),
            "resolved_by": state.get("confidence_resolved_by"),
            "plan_context_keys": list((state.get("plan_context") or {}).keys()),
            "sub_tasks_count": len(state.get("sub_tasks") or []),
        },
    )

    try:
        from services.intent_trace import trace_stage

        trace_stage(
            "planner",
            route_intent=state.get("intent"),
            resolved_by=state.get("confidence_resolved_by"),
            action=state.get("action"),
        )
    except (OSError, ValueError, TypeError) as exc:
        logger.warning(
            "planner_trace_failed",
            extra={"error_type": type(exc).__name__, "error": str(exc)[:200]},
        )

    from services.session_history import get_dialogue_history

    intent_result = understanding_to_intent_result(state)
    logger.info(
        "planner_ir",
        extra={
            "session_id": state.get("session_id"),
            "ir_primary_intent": intent_result.primary_intent,
            "ir_slots": intent_result.slots,
            "ir_missing": list(intent_result.missing),
            "ir_query_type": intent_result.query_type.value,
        },
    )
    conf_meta = state.get("plan_context", {}).get("conf_meta") or {}
    history = get_dialogue_history(
        state["session_id"], state.get("history")
    )
    pending = dm_pending_raw(state["session_id"])
    logger.info(
        "planner_pending",
        extra={
            "session_id": state.get("session_id"),
            "pending": pending,
        },
    )

    result = plan_route_and_action(
        intent_result,
        conf_meta,
        query=state["query"],
        session_id=state["session_id"],
        history=history,
        pending=pending,
    )
    logger.info(
        "planner_OUT",
        extra={
            "session_id": state.get("session_id"),
            "result_keys": list(result.keys()),
            "result_action": result.get("action"),
            "result_intent": result.get("intent"),
            "result_slots": result.get("slots"),
            "result_missing": result.get("missing"),
            "result_thought": (result.get("thought") or "")[:80],
            "result_pending_intent": result.get("pending_intent"),
        },
    )
    return with_phase(ConversationPhase.PLANNING, result)


def ask_user_node(state: AgentState) -> Dict[str, Any]:
    """询问用户节点（本轮结束，等待下一次 /ask）"""
    from ..conversation_phase import ConversationPhase, with_phase
    from ..state import Message

    thought = state.get("thought", "请问您补充更多信息。")
    return with_phase(
        ConversationPhase.WAITING_SLOT,
        {
            "thought": thought,
            "full_answer": thought,
            "history": [
                Message(role="user", content=state["query"]),
                Message(role="assistant", content=thought),
            ],
        },
    )
