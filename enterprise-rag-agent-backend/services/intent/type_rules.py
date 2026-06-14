# -*- coding: utf-8 -*-
"""
单轮意图类型规则表（ind-10）：表驱动 determine_type。

规则按 priority 升序匹配，首个命中生效（与旧 if-else 栈顺序一致）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

from .intent_config import SINGLE_MATCH_CONFIDENCE, TYPE_RULE_LOW_CONFIDENCE
from .models import ConfidenceLevel, QueryType, RuleScore
from .rules_config import (
    ACTION_KEYWORDS,
    KNOWLEDGE_OBJECTS,
    PERSONAL_LEAVE_REGEX,
    RAG_PHRASES,
    TOOL_KEYWORDS,
    has_leave_action_context,
    has_reimburse_action_context,
    match_ambiguous_action_intent,
    match_attendance_policy_inquiry,
    match_employee_info_inquiry,
    match_employee_leave_inquiry,
    match_reimburse_submit_intent,
    match_strong_rag_phrase,
    match_strong_tool_phrase,
    match_unscoped_submit_intent,
    needs_search,
    needs_tool_call,
)
from .handlers.checkers import is_leave_submit_request

LeaveDaysPattern1 = re.compile(r"请\s*\d+\s*天(?:的)?(?:年|事|病|婚|产)?假")
LeaveDaysPattern2 = re.compile(r"请(?:年|事|病|婚|产)?假\s*\d+\s*天")


@dataclass(frozen=True)
class TypeRule:
    name: str
    priority: int
    match: Callable[..., bool]
    query_type: QueryType
    tool_name: Optional[str] = None
    high: bool = False
    low_confidence: float = 0.0


@dataclass
class TypeRuleContext:
    query: str
    context: Optional[str]
    rule_score: RuleScore
    level: ConfidenceLevel
    confidence: float

    def high(self, level: Optional[ConfidenceLevel] = None, conf: Optional[float] = None) -> Tuple[ConfidenceLevel, float]:
        base_level = level or self.level
        base_conf = conf if conf is not None else self.confidence
        return ConfidenceLevel.HIGH, max(base_conf, SINGLE_MATCH_CONFIDENCE)


def _apply_rule(
    rule: TypeRule, ctx: TypeRuleContext
) -> Tuple[QueryType, Optional[str], ConfidenceLevel, float, str]:
    if rule.low_confidence > 0:
        return (
            rule.query_type,
            rule.tool_name,
            ConfidenceLevel.LOW,
            rule.low_confidence,
            rule.name,
        )
    if rule.high:
        hl, hc = ctx.high()
        return rule.query_type, rule.tool_name, hl, hc, rule.name
    return rule.query_type, rule.tool_name, ctx.level, ctx.confidence, rule.name


def _match_personal_leave(ctx: TypeRuleContext) -> bool:
    return bool(PERSONAL_LEAVE_REGEX.search(ctx.query))


def _match_strong_rag(ctx: TypeRuleContext) -> bool:
    return bool(match_strong_rag_phrase(ctx.query))


def _match_attendance_policy(ctx: TypeRuleContext) -> bool:
    return bool(match_attendance_policy_inquiry(ctx.query))


def _match_reimburse_submit(ctx: TypeRuleContext) -> bool:
    return bool(
        match_reimburse_submit_intent(ctx.query)
        or (
            match_strong_tool_phrase(ctx.query)
            and has_reimburse_action_context(ctx.query, context=ctx.context)
        )
    )


def _match_unscoped(ctx: TypeRuleContext) -> bool:
    return bool(match_unscoped_submit_intent(ctx.query, context=ctx.context))


def _match_leave_submit(ctx: TypeRuleContext) -> bool:
    return bool(is_leave_submit_request(ctx.query))


def _match_leave_days(ctx: TypeRuleContext) -> bool:
    return bool(LeaveDaysPattern1.search(ctx.query) or LeaveDaysPattern2.search(ctx.query))


def _match_action_kw(ctx: TypeRuleContext) -> bool:
    return any(kw in ctx.query for kw in ACTION_KEYWORDS)


def _match_leave_strong_tool(ctx: TypeRuleContext) -> bool:
    return bool(
        match_strong_tool_phrase(ctx.query)
        and has_leave_action_context(ctx.query, context=ctx.context)
    )


def _match_ambiguous(ctx: TypeRuleContext) -> bool:
    return bool(match_ambiguous_action_intent(ctx.query))


def _match_employee_info(ctx: TypeRuleContext) -> bool:
    return bool(match_employee_info_inquiry(ctx.query))


def _match_bare_name(ctx: TypeRuleContext) -> bool:
    from .person_name import is_bare_person_name

    return bool(is_bare_person_name(ctx.query))


def _match_employee_leave(ctx: TypeRuleContext) -> bool:
    return bool(match_employee_leave_inquiry(ctx.query))


def _match_tool_attendance(ctx: TypeRuleContext) -> bool:
    return any(kw in ctx.query for kw in TOOL_KEYWORDS["attendance"]) and not match_attendance_policy_inquiry(
        ctx.query
    )


def _match_tool_salary(ctx: TypeRuleContext) -> bool:
    return any(kw in ctx.query for kw in TOOL_KEYWORDS["salary"])


def _match_tool_department(ctx: TypeRuleContext) -> bool:
    return any(kw in ctx.query for kw in TOOL_KEYWORDS["department"])


def _match_tool_leave_status(ctx: TypeRuleContext) -> bool:
    return any(pattern in ctx.query for pattern in TOOL_KEYWORDS["leave_status"])


def _match_rag_phrase(ctx: TypeRuleContext) -> bool:
    return any(phrase in ctx.query for phrase in RAG_PHRASES)


def _match_knowledge_object(ctx: TypeRuleContext) -> bool:
    return any(obj in ctx.query for obj in KNOWLEDGE_OBJECTS)


def _match_needs_search_only(ctx: TypeRuleContext) -> bool:
    return bool(needs_search(ctx.query) and not needs_tool_call(ctx.query))


TYPE_RULES: Tuple[TypeRule, ...] = (
    TypeRule("personal_leave_balance", 10, _match_personal_leave, QueryType.TOOL_QUERY, "query_leave_balance", high=True),
    TypeRule("strong_rag_phrase", 20, _match_strong_rag, QueryType.RAG_QUERY, high=True),
    TypeRule("attendance_policy", 30, _match_attendance_policy, QueryType.RAG_QUERY, high=True),
    TypeRule("reimburse_submit", 40, _match_reimburse_submit, QueryType.TOOL_ACTION, "submit_reimbursement", high=True),
    TypeRule("unscoped_submit", 50, _match_unscoped, QueryType.LOW_CONFIDENCE, low_confidence=TYPE_RULE_LOW_CONFIDENCE),
    TypeRule("leave_submit", 60, _match_leave_submit, QueryType.TOOL_ACTION, "submit_leave_approval", high=True),
    TypeRule("leave_days_pattern", 70, _match_leave_days, QueryType.TOOL_ACTION, "submit_leave_approval", high=True),
    TypeRule("action_keyword", 80, _match_action_kw, QueryType.TOOL_ACTION, "submit_leave_approval", high=True),
    TypeRule("leave_strong_tool", 90, _match_leave_strong_tool, QueryType.TOOL_ACTION, "submit_leave_approval", high=True),
    TypeRule("ambiguous_action", 100, _match_ambiguous, QueryType.LOW_CONFIDENCE, low_confidence=TYPE_RULE_LOW_CONFIDENCE),
    TypeRule("employee_info_inquiry", 110, _match_employee_info, QueryType.TOOL_QUERY, "query_employee_info", high=True),
    TypeRule("bare_person_name", 120, _match_bare_name, QueryType.TOOL_QUERY, "query_employee_info", high=True),
    TypeRule("employee_leave_inquiry", 130, _match_employee_leave, QueryType.TOOL_QUERY, "get_approval_status", high=True),
    TypeRule("tool_attendance", 140, _match_tool_attendance, QueryType.TOOL_QUERY, "query_attendance"),
    TypeRule("tool_salary", 150, _match_tool_salary, QueryType.TOOL_QUERY, "query_salary"),
    TypeRule("tool_department", 160, _match_tool_department, QueryType.TOOL_QUERY, "query_employee_info"),
    TypeRule("tool_leave_status", 170, _match_tool_leave_status, QueryType.TOOL_QUERY, "get_approval_status"),
    TypeRule("rag_phrase", 180, _match_rag_phrase, QueryType.RAG_QUERY),
    TypeRule("knowledge_object", 190, _match_knowledge_object, QueryType.RAG_QUERY),
    TypeRule("needs_search_only", 200, _match_needs_search_only, QueryType.RAG_QUERY, high=True),
)


def match_type_rules(
    query: str,
    context: Optional[str],
    rule_score: RuleScore,
    level: ConfidenceLevel,
    confidence: float,
) -> Tuple[QueryType, Optional[str], RuleScore, ConfidenceLevel, float, str]:
    """返回 (query_type, tool_name, rule_score, level, confidence, matched_rule_name)。"""
    ctx = TypeRuleContext(
        query=query,
        context=context,
        rule_score=rule_score,
        level=level,
        confidence=confidence,
    )
    for rule in TYPE_RULES:
        if rule.match(ctx):
            qt, tool, lv, conf, name = _apply_rule(rule, ctx)
            return qt, tool, rule_score, lv, conf, name
    return QueryType.RAG_QUERY, None, rule_score, level, confidence, "default_rag"
