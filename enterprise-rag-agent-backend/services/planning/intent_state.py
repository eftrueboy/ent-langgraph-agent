# -*- coding: utf-8 -*-
"""IntentUnderstanding ↔ AgentState 理解层序列化（Phase 2）。"""
from __future__ import annotations

from typing import Any, Dict

from services.intent.models import IntentResult, IntentUnderstanding


def _confidence_patch(u: IntentUnderstanding) -> Dict[str, Any]:
    h = u.hints or {}
    reasoning = h.get("reasoning_lines") or []
    out: Dict[str, Any] = {
        "confidence": float(h.get("confidence") or 1.0),
        "confidence_level": h.get("confidence_level") or "high",
        "confidence_resolved_by": h.get("confidence_resolved_by") or "rules",
        "query_type": h.get("query_type"),
        "primary_intent": u.primary_intent,
        "reasoning": "; ".join(reasoning) if reasoning else "",
    }
    dc = h.get("degraded_code")
    if dc:
        out["degraded_code"] = dc
    return out


def intent_result_to_understanding_state(
    intent_result: IntentResult,
    conf_meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Intent 节点出口：IntentUnderstanding + 兼容镜像字段，不含 route/action。"""
    u = intent_result.to_understanding(conf_meta)
    return {
        "understanding": u.to_dict(),
        **_confidence_patch(u),
        "slots": dict(u.slots),
        "missing": list(u.missing),
        "plan_context": {"conf_meta": dict(conf_meta)},
        "intent": None,
        "action": None,
        "sub_tasks": [],
        "rag_tasks": [],
        "execution_mode": "",
        "dag": {},
        "execution_layers": [],
    }


def understanding_to_intent_result(state: Dict[str, Any]) -> IntentResult:
    """从 AgentState 理解层还原 IntentResult（优先 understanding 契约）。"""
    raw = state.get("understanding")
    if raw:
        return IntentUnderstanding.from_state_dict(raw).to_intent_result()

    # 兼容旧 checkpoint / 测试直注 plan_context
    from services.intent.models import ConfidenceLevel, QueryType, RuleScore, SubTask

    ctx = state.get("plan_context") or {}
    reasoning = ctx.get("reasoning_lines")
    if not reasoning:
        raw_r = state.get("reasoning") or ""
        reasoning = [s.strip() for s in raw_r.split(";") if s.strip()]

    sub_tasks = [
        SubTask(
            task_id=st.get("task_id") or "",
            query=st.get("query") or "",
            route=st.get("route") or "",
            tool_name=st.get("tool_name"),
            params=dict(st.get("params") or {}),
            depends_on=list(st.get("depends_on") or []),
            output_var=st.get("output_var"),
        )
        for st in ctx.get("classified_sub_tasks") or []
    ]

    qt = state.get("query_type") or "rag_query"
    cl = state.get("confidence_level") or "high"

    return IntentResult(
        query_type=QueryType(qt),
        primary_intent=state.get("primary_intent"),
        slots=dict(state.get("slots") or {}),
        missing=list(state.get("missing") or []),
        reasoning=list(reasoning),
        sub_tasks=sub_tasks,
        confidence=float(state.get("confidence") or 1.0),
        confidence_level=ConfidenceLevel(cl),
        rule_scores=RuleScore(),
        dialogue_resolved_by=ctx.get("dialogue_resolved_by"),
        route_source=ctx.get("route_source"),
        route_transition=ctx.get("route_transition"),
        matched_type_rule=ctx.get("matched_type_rule"),
    )
