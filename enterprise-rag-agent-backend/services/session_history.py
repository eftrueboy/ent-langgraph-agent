# -*- coding: utf-8 -*-
"""
跨请求会话历史（Redis/内存后端）

【存储分工】
- Redis/memory（memory_service）：跨 HTTP 请求的对外对话历史，供意图分类、RAG 重写、多轮补槽。
- LangGraph checkpoint（thread_id=session_id）：单次 /ask 内的图状态；history 通道在每次请求入口用
  「整段替换」载入 Redis 历史，避免与 checkpoint 累加重复。
- pending_intent（memory_service）：工具参数补全状态，与 history 独立。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from services.memory_service import get_history, update_history

# 写入 state.history 首条时触发「整段替换」，见 state.merge_history
HISTORY_REPLACE_ROLE = "__history_replace__"


def merge_history(
    left: Optional[List[Dict[str, Any]]],
    right: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """LangGraph history 归并：支持整段替换或追加。"""
    left = left or []
    right = right or []
    if not right:
        return list(left)
    if right[0].get("role") == HISTORY_REPLACE_ROLE:
        return list(right[1:])
    return list(left) + list(right)


def wrap_prior_history(prior: List[dict]) -> List[dict]:
    """将 Redis 历史包装为可替换写入 AgentState.history 的列表。"""
    if not prior:
        return []
    return [{"role": HISTORY_REPLACE_ROLE, "content": ""}, *prior]


def get_dialogue_history(
    session_id: str,
    state_history: Optional[List[dict]] = None,
) -> List[dict]:
    """
    供 NLU/RAG 使用的对话历史。

    跨请求以 Redis 为准；同一次 /ask 内若 state 比 Redis 更长（图内追加），则采用 state。
    """
    redis_hist = get_history(session_id)
    state_history = state_history or []
    if len(state_history) <= len(redis_hist):
        return list(redis_hist)
    return list(state_history)


def load_prior_history(session_id: str) -> List[dict]:
    """本回合开始前已持久化的历史（不含当前 query）。"""
    return get_history(session_id)


def persist_turn(session_id: str, user_query: str, assistant_content: str) -> None:
    """本回合结束后写入 Redis。"""
    q = (user_query or "").strip()
    a = (assistant_content or "").strip()
    if q:
        update_history(session_id, "user", q)
    if a:
        update_history(session_id, "assistant", a)
