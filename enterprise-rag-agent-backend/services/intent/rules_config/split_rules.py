# -*- coding: utf-8 -*-
"""Query 拆分与流程咨询判定（P0-3）。"""
from __future__ import annotations

import re
from typing import Tuple

from .rag_phrases import KNOWLEDGE_OBJECTS, RAG_PHRASES, match_strong_rag_phrase
from .routing_signals import needs_search, needs_tool_call
from .tool_phrases import (
    ATTENDANCE_KEYWORDS,
    DEPARTMENT_KEYWORDS,
    LEAVE_STATUS_PATTERNS,
    PERSONAL_LEAVE_REGEX,
    SALARY_KEYWORDS,
)
from .write_action_rules import match_reimburse_submit_intent

WEAK_SPLIT_SEPARATORS: Tuple[str, ...] = ("顺便", "另外", "同时", "并且")


def has_weak_split_separator(query: str) -> bool:
    return any(sep in (query or "") for sep in WEAK_SPLIT_SEPARATORS)


def _has_concurrent_tool_signal(query: str) -> bool:
    """是否存在并发的工具查询意图（部门/考勤/薪资/个人余额/请假提交等）。"""
    if PERSONAL_LEAVE_REGEX.search(query):
        return True
    # 【关键】请假提交请求（"帮我请3天年假"）不应被视为流程咨询
    from ..handlers.checkers import is_leave_submit_request
    if is_leave_submit_request(query):
        return True
    if re.search(r"[\u4e00-\u9fa5]{2,4}的", query):
        return True
    for kw in (
        DEPARTMENT_KEYWORDS
        + ATTENDANCE_KEYWORDS
        + SALARY_KEYWORDS
        + LEAVE_STATUS_PATTERNS
    ):
        if kw in query:
            return True
    return False


def is_process_inquiry(query: str) -> bool:
    """是否为流程/制度类知识咨询（Ask About Action，非 Execute Action）。"""
    if _has_concurrent_tool_signal(query):
        return False
    if match_strong_rag_phrase(query):
        return True
    for phrase in RAG_PHRASES:
        if phrase in query:
            return True
    for obj in KNOWLEDGE_OBJECTS:
        if obj in query:
            return True
    if needs_search(query) and not needs_tool_call(query):
        return True
    return False


def should_skip_split(query: str) -> bool:
    """
    纯流程/制度咨询时不做逗号拆分，避免「我想请假，需要什么流程」被拆散。
    明确请假申请（含天数/日期）也不拆分，避免「帮我请3天年假，从下周一」被拆成 RAG。

    若同时含部门/薪资/考勤等工具信号（如「李四在哪个部门，请假流程是什么」），
    仍允许拆分以保留多意图。

    核心原则：仅做「是否含多意图信号」的粗筛；最终决策由 classify_single 二次确认。
    与 classify_single 使用同一信号（type_rules），防止 split_rules 独立维护 duplicate 逻辑。
    """
    from ..handlers.leave_handler import is_leave_submit_request as _is_leave_submit

    # 明确申请意图：整句已含天数/日期 → 不拆（classify_single 必命中 TOOL_ACTION）
    if _is_leave_submit(query):
        if has_weak_split_separator(query):
            return False
        return True

    # 明确报销提交 → 不拆
    if match_reimburse_submit_intent(query):
        return True

    # 无强 RAG 信号 → 允许拆分（由 classify_single 决定最终类型）
    if match_strong_rag_phrase(query) is None:
        return False

    # 有并发工具信号 → 允许拆分
    if _has_concurrent_tool_signal(query):
        return False

    # 强 RAG 且无并发信号 → 默认不拆；但用 classify_single 二次确认
    # 若 classify_single 判定为 TOOL_*（强 RAG Phrase 误判被 type_rules 覆盖），则拆
    from services.intent.classifier.rule_based import classify_single

    result = classify_single(query)
    if result.query_type.value.startswith("tool_"):
        return False
    return True


# 兼容旧名
is_leave_process_inquiry = is_process_inquiry
