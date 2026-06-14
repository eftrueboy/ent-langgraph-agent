# -*- coding: utf-8 -*-
"""知识库检索节点。"""
import logging
from typing import Dict, Any

from ..conversation_phase import ConversationPhase, with_phase
from ..state import AgentState, Action

logger = logging.getLogger(__name__)


def _search_out(patch: Dict[str, Any]) -> Dict[str, Any]:
    if patch.get("action") == Action.ASK_USER.value:
        return with_phase(ConversationPhase.WAITING_SLOT, patch)
    if patch.get("error"):
        return with_phase(ConversationPhase.ERROR, patch)
    return with_phase(ConversationPhase.RAG_SEARCHING, patch)


async def search_node(state: AgentState) -> Dict[str, Any]:
    """知识库检索节点"""
    logger.info(
        "search_node_started",
        extra={
            "session_id": state.get("session_id"),
            "has_rewritten_query": bool(state.get("rewritten_query")),
            "execution_mode": state.get("execution_mode"),
        },
    )

    try:
        from services.intent_trace import trace_stage

        trace_stage("rag_retrieve", query=state.get("query", "")[:120])
    except (OSError, ValueError, TypeError) as exc:
        logger.warning(
            "search_trace_failed",
            extra={"error_type": type(exc).__name__, "error": str(exc)[:200]},
        )

    from services.rag_service import retrieve_docs_core

    query = state["query"]
    search_query = state.get("rewritten_query") or query
    session_id = state["session_id"]
    from services.session_history import get_dialogue_history

    history = get_dialogue_history(session_id, state.get("history"))

    try:
        result = await retrieve_docs_core(query, search_query, history)

        if len(result) == 3:
            context, sources, source_mapping = result
        else:
            context, sources = result
            source_mapping = {}

        logger.info(
            "search_node_succeeded",
            extra={"session_id": session_id, "source_count": len(sources)},
        )

        out = {
            "search_context": context,
            "sources": sources,
            "source_mapping": source_mapping,
            "search_relevant": bool(context and len(context.strip()) > 50),
        }
        if state.get("execution_mode") == "hybrid":
            from services.planning.replan import replan_after_rag

            out.update(replan_after_rag(state, []))
        elif state.get("execution_mode") == "dependent":
            completed = list(state.get("completed_tasks") or [])
            current_id = state.get("current_task_id", "")
            if current_id and current_id not in completed:
                completed.append(current_id)
            from services.planning.replan import replan_after_rag

            out.update(replan_after_rag(state, completed))
        return _search_out(out)

    except (RuntimeError, ValueError, TypeError) as exc:
        logger.warning(
            "search_node_retrieve_failed",
            extra={
                "session_id": session_id,
                "error_type": type(exc).__name__,
                "error": str(exc)[:200],
            },
        )
        # 最后一层降级：仍尝试关键词检索，避免 Embedding 宕机时直接报错
        try:
            from rag.keyword_fallback import keyword_search_documents
            from rag.generator import format_docs

            docs = keyword_search_documents(query, k=20)
            if docs:
                context = format_docs(docs)
                sources = [d.metadata.get("source", "未知") for d in docs]
                logger.info(
                    "search_node_keyword_fallback_hit",
                    extra={"session_id": session_id, "doc_count": len(docs)},
                )
                return _search_out(
                    {
                        "search_context": context,
                        "sources": sources,
                        "source_mapping": {},
                        "search_relevant": bool(context and len(context.strip()) > 50),
                        "degraded_code": "rag_keyword_fallback",
                    }
                )
        except (RuntimeError, ValueError, TypeError, AttributeError) as fallback_exc:
            logger.warning(
                "search_node_keyword_fallback_failed",
                extra={
                    "session_id": session_id,
                    "error_type": type(fallback_exc).__name__,
                    "error": str(fallback_exc)[:200],
                },
            )

        from services.planning.replan import replan_after_rag

        return _search_out(
            {
                "error": str(exc),
                "search_context": None,
                "sources": [],
                "source_mapping": {},
                "search_relevant": False,
                **replan_after_rag(state, []),
            }
        )
