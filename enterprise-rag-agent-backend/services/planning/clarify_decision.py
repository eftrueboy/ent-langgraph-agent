# -*- coding: utf-8 -*-
"""
澄清 / ASK_USER 决策（Planner 层唯一消费 clarify_thought 的模块）。

``meta.clarify_thought`` 来源（均在此统一转为 ASK_USER）：
- ``confidence_routing`` → LLM 仲裁（``arbitrate_with_llm`` 写入 ``llm_clarify``）
- ``route_from_intent`` → tool_guard
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from services.intent.models import IntentResult, QueryType
from services.intent.rules_config import get_clarification_message, match_ambiguous_action_intent

ASK_USER = "ASK_USER"


def resolve_clarify_decision(
    intent_result: IntentResult,
    meta: Dict[str, Any],
    query: str,
) -> Optional[Dict[str, str]]:
    """
    是否应 ASK_USER（Planner 决策）。

    优先读 confidence 层写入的 clarify_* 提示；LOW_CONFIDENCE 类型兜底推断。
    """
    thought = (meta.get("clarify_thought") or "").strip()
    if thought:
        return {
            "action": ASK_USER,
            "thought": thought,
            "reason": meta.get("clarify_reason") or "clarify",
            "source": meta.get("clarify_source") or "planner",
        }

    if intent_result.query_type == QueryType.LOW_CONFIDENCE:
        reason = None
        for line in intent_result.reasoning or []:
            if line.startswith("需澄清:"):
                reason = line.split(":", 1)[-1]
                break
        if not reason:
            reason = match_ambiguous_action_intent(query) or "low_confidence"
        return {
            "action": ASK_USER,
            "thought": get_clarification_message(query, reason),
            "reason": reason,
            "source": "rules:clarify",
        }

    return None


def peek_clarify_action(meta: Dict[str, Any]) -> Optional[str]:
    """有 clarify 提示则 ASK_USER（测试/工具用）。"""
    if (meta.get("clarify_thought") or "").strip():
        return ASK_USER
    return None
