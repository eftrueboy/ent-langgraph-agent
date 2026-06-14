# -*- coding: utf-8 -*-
"""Pending 状态机路由与结果构造。"""
from __future__ import annotations

from typing import Callable, Optional, Tuple

from .models import ConfidenceLevel, IntentResult, QueryType, RuleScore
from .pending_models import PendingResolutionContext, PendingTransition, PendingSnapshot, REASON_TEXT


def build_pending_result(
    *,
    transition: PendingTransition,
    query_type: QueryType,
    primary_intent: Optional[str],
    slots: dict,
    missing: list,
    sub_tasks: Optional[list] = None,
    confidence: float = 0.9,
    extra_reasoning: Optional[list[str]] = None,
) -> IntentResult:
    label = REASON_TEXT.get(transition, transition.value)
    reasoning = [f"多轮补全: {label}"]
    if extra_reasoning:
        reasoning.extend(extra_reasoning)
    return IntentResult(
        query_type=query_type,
        primary_intent=primary_intent,
        slots=slots,
        missing=missing,
        reasoning=reasoning,
        sub_tasks=list(sub_tasks or []),
        confidence=confidence,
        confidence_level=ConfidenceLevel.HIGH,
        rule_scores=RuleScore(),
        route_source="pending_fsm",
        route_transition=transition.value,
    )


PendingHandler = Callable[[PendingResolutionContext], Optional[IntentResult]]
PendingPredicate = Callable[[PendingSnapshot], bool]
PendingDispatchEntry = Tuple[PendingPredicate, PendingHandler]
