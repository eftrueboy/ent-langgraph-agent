# -*- coding: utf-8 -*-
"""Query Rewrite 节点（LangGraph 显式 RAG 子步）。"""
import logging
from typing import Dict, Any

from ..conversation_phase import ConversationPhase, with_phase
from ..state import AgentState

logger = logging.getLogger(__name__)


async def rewrite_query_node(state: AgentState) -> Dict[str, Any]:
    logger.info(
        "rewrite_query_started",
        extra={"session_id": state.get("session_id")},
    )

    query = state["query"]
    session_id = state["session_id"]

    # P0 修复：若 query_preprocess 已做过 rewrite，跳过以避免重复调用 LLM
    pre_resolved = state.get("preprocess_resolved", False)
    pre_by = state.get("preprocess_resolved_by", "none")

    if pre_resolved and "rewrite" in pre_by:
        logger.info(
            "rewrite_query_skipped_preprocessed",
            extra={
                "session_id": session_id,
                "preprocess_resolved_by": pre_by,
                "query": query[:80],
            },
        )
        return with_phase(
            ConversationPhase.RAG_REWRITING,
            {
                "rewritten_query": query,
                "rag_rewrite_raw": None,
            },
        )

    # 【关键】pending 是写工具时，不做 rewrite（由 pending_fsm 处理补槽）
    try:
        from services.dialogue_manager import dm_pending_raw
        from services.intent.handlers import is_pending_write_tool
        p = dm_pending_raw(session_id)
        if is_pending_write_tool(p):
            logger.info(
                "rewrite_query_skipped_pending_write",
                extra={"session_id": session_id, "query": query[:80]},
            )
            return with_phase(
                ConversationPhase.RAG_REWRITING,
                {
                    "rewritten_query": query,
                    "rag_rewrite_raw": None,
                },
            )
    except Exception:
        pass

    from services.rag_service import rewrite_query, _compose_search_query
    from services.session_history import get_dialogue_history

    history = get_dialogue_history(session_id, state.get("history"))

    rewritten = await rewrite_query(query, history)
    final_search_query = _compose_search_query(query, rewritten)

    try:
        from services.intent_trace import trace_stage

        trace_stage(
            "rag_rewrite",
            original=query,
            rewritten=rewritten,
            final_query=final_search_query,
        )
    except (OSError, ValueError, TypeError) as exc:
        logger.warning(
            "rewrite_query_trace_failed",
            extra={"error_type": type(exc).__name__, "error": str(exc)[:200]},
        )

    logger.info(
        "rewrite_query_succeeded",
        extra={"session_id": session_id, "rewritten_changed": final_search_query != query},
    )

    return with_phase(
        ConversationPhase.RAG_REWRITING,
        {
            "rewritten_query": final_search_query,
            "rag_rewrite_raw": rewritten,
        },
    )
