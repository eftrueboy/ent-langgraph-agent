# -*- coding: utf-8 -*-
"""LLM 仲裁：结构化 prompt（system + user JSON 上下文）。"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from tools.tool_schema import format_tools_for_planner
from utils.log_sanitize import sanitize_history_for_log, sanitize_query_for_log

from .models import IntentResult

SYSTEM_ARBITRATION = """你是企业办公助手的路由仲裁器。只输出一个 JSON 对象，不要 markdown 或其它文字。

字段说明：
- route: "search" | "tool" | "ask_user"
- tool: 工具名或 null（route=tool 时必填且合法）
- clarification: route=ask_user 时向用户提问的短句，否则 null
- reason: 一句话裁决理由

路由规则：
- 查制度/流程/政策/手册 → route=search
- 查具体员工数据/审批/请假 → route=tool 并填 tool
- 过于模糊 → route=ask_user 并写 clarification
"""


def build_arbitration_context(
    query: str,
    intent_result: IntentResult,
    history: Optional[List[dict]] = None,
) -> Dict[str, Any]:
    """结构化上下文（写入 user message，便于审计与脱敏）。"""
    scores = intent_result.rule_scores
    return {
        "task": "intent_arbitration",
        "query": sanitize_query_for_log(query, max_len=500),
        "rule_scores": {
            "rag": round(scores.rag_score, 2),
            "tool": round(scores.tool_score, 2),
            "action": round(scores.action_score, 2),
            "gap": round(scores.gap, 2),
        },
        "rule_classification": {
            "query_type": intent_result.query_type.value,
            "primary_intent": intent_result.primary_intent,
        },
        "history": sanitize_history_for_log(history),
        "available_tools": format_tools_for_planner(),
        "output_schema": {
            "route": "search | tool | ask_user",
            "tool": "tool_name | null",
            "clarification": "string | null",
            "reason": "string",
        },
    }


def build_arbitration_messages(
    query: str,
    intent_result: IntentResult,
    history: Optional[List[dict]] = None,
) -> List[Dict[str, str]]:
    ctx = build_arbitration_context(query, intent_result, history)
    return [
        {"role": "system", "content": SYSTEM_ARBITRATION},
        {
            "role": "user",
            "content": json.dumps(ctx, ensure_ascii=False, indent=2),
        },
    ]
