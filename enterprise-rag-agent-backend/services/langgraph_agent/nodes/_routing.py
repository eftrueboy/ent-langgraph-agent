# -*- coding: utf-8 -*-
"""意图结果 -> LangGraph 路由字段（薄 re-export，映射见 services/intent/route_map.py）。"""
from typing import Dict, Any

from services.intent.route_map import (
    _build_hybrid_result,
    _build_parallel_tools_result,
    _build_tool_result,
    map_intent_to_route,
    subtask_to_dict,
)

_subtask_to_dict = subtask_to_dict


def _confidence_state_fields(intent_result, meta: Dict[str, Any]) -> Dict[str, Any]:
    """写入 AgentState 的置信度字段"""
    reasoning = intent_result.reasoning or []
    return {
        "confidence": meta.get("confidence", intent_result.confidence),
        "confidence_level": meta.get(
            "confidence_level", intent_result.confidence_level.value
        ),
        "confidence_resolved_by": meta.get("confidence_resolved_by", "rules"),
        "query_type": intent_result.query_type.value,
        "primary_intent": intent_result.primary_intent,
        "reasoning": "; ".join(reasoning) if reasoning else "",
        "degraded_code": meta.get("degraded_code"),
    }
