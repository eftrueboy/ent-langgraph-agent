# -*- coding: utf-8 -*-
"""单轮 LangGraph 运行时阶段（可观测 FSM，Phase 1）。"""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict


class ConversationPhase(str, Enum):
    """单轮 /ask 图内阶段；与跨轮 ``DMState``（pending.state）互补。"""

    IDLE = "IDLE"
    QUERY_PREPROCESSING = "QUERY_PREPROCESSING"
    UNDERSTANDING = "UNDERSTANDING"
    SLOT_FILLING = "SLOT_FILLING"
    PLANNING = "PLANNING"
    WAITING_SLOT = "WAITING_SLOT"
    TOOL_RUNNING = "TOOL_RUNNING"
    RAG_REWRITING = "RAG_REWRITING"
    RAG_SEARCHING = "RAG_SEARCHING"
    GENERATING = "GENERATING"
    ERROR = "ERROR"
    DONE = "DONE"


def with_phase(phase: ConversationPhase, patch: Dict[str, Any]) -> Dict[str, Any]:
    """合并节点输出与 conversation_phase。"""
    out = dict(patch)
    out["conversation_phase"] = phase.value
    return out
