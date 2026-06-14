# -*- coding: utf-8 -*-
"""
意图分类规则 — 薄聚合层（P0-3）

按域拆分至子模块，本文件仅 re-export，保持 ``from services.intent.rules_config import ...`` 不变。

子模块：
- rag_phrases：强/弱 RAG、制度对象
- tool_phrases：强 Tool、工具关键词、路由工具 pattern
- write_action_rules：请假/报销提交语境、模糊/无域提交
- clarifications：澄清文案
- split_rules：整句不拆分、流程咨询判定
- routing_signals：needs_search / needs_tool_call
"""
from __future__ import annotations

from .clarifications import (
    CLARIFICATION_GENERIC,
    CLARIFICATION_GENERIC_SUBMIT,
    CLARIFICATION_LEAVE,
    CLARIFICATION_REIMBURSE_SUBMIT,
    get_clarification_message,
)
from .rag_phrases import (
    KNOWLEDGE_OBJECTS,
    RAG_PHRASES,
    STRONG_RAG_PHRASES,
    STRONG_RAG_REGEXES,
    match_attendance_policy_inquiry,
    match_strong_rag_phrase,
)
from .routing_signals import (
    ROUTING_KNOWLEDGE_KEYWORDS,
    ROUTING_LEAVE_DAYS_PATTERNS,
    ROUTING_TOOL_PATTERNS,
    needs_search,
    needs_tool_call,
)
from .split_rules import (
    WEAK_SPLIT_SEPARATORS,
    has_weak_split_separator,
    is_leave_process_inquiry,
    is_process_inquiry,
    should_skip_split,
)
from .tool_phrases import (
    ACTION_KEYWORDS,
    ATTENDANCE_KEYWORDS,
    DEPARTMENT_KEYWORDS,
    LEAVE_CONTEXT_KEYWORDS,
    LEAVE_STATUS_PATTERNS,
    PERSONAL_LEAVE_REGEX,
    ROUTING_FLAT_TOOL_EXTRA,
    RUNTIME_OBJECTS,
    SALARY_KEYWORDS,
    STRONG_TOOL_PHRASES,
    TOOL_KEYWORDS,
    flat_tool_keywords,
    match_employee_info_inquiry,
    match_employee_leave_inquiry,
    match_strong_tool_phrase,
)
from .write_action_rules import (
    AMBIGUOUS_LEAVE_EXACT,
    has_leave_action_context,
    has_reimburse_action_context,
    is_reimbursement_context,
    match_ambiguous_action_intent,
    match_reimburse_submit_intent,
    match_unscoped_submit_intent,
)

__all__ = [
    "STRONG_RAG_PHRASES",
    "STRONG_RAG_REGEXES",
    "STRONG_TOOL_PHRASES",
    "RAG_PHRASES",
    "ACTION_KEYWORDS",
    "TOOL_KEYWORDS",
    "PERSONAL_LEAVE_REGEX",
    "KNOWLEDGE_OBJECTS",
    "RUNTIME_OBJECTS",
    "ATTENDANCE_KEYWORDS",
    "SALARY_KEYWORDS",
    "DEPARTMENT_KEYWORDS",
    "LEAVE_STATUS_PATTERNS",
    "LEAVE_CONTEXT_KEYWORDS",
    "match_attendance_policy_inquiry",
    "match_strong_rag_phrase",
    "match_employee_info_inquiry",
    "match_employee_leave_inquiry",
    "match_strong_tool_phrase",
    "is_process_inquiry",
    "should_skip_split",
    "is_leave_process_inquiry",
    "match_ambiguous_action_intent",
    "get_clarification_message",
    "CLARIFICATION_LEAVE",
    "CLARIFICATION_GENERIC",
    "CLARIFICATION_REIMBURSE_SUBMIT",
    "CLARIFICATION_GENERIC_SUBMIT",
    "AMBIGUOUS_LEAVE_EXACT",
    "match_reimburse_submit_intent",
    "is_reimbursement_context",
    "match_unscoped_submit_intent",
    "has_leave_action_context",
    "has_reimburse_action_context",
    "needs_search",
    "needs_tool_call",
    "flat_tool_keywords",
    "ROUTING_KNOWLEDGE_KEYWORDS",
    "ROUTING_TOOL_PATTERNS",
    "WEAK_SPLIT_SEPARATORS",
    "has_weak_split_separator",
    "ROUTING_LEAVE_DAYS_PATTERNS",
    "ROUTING_FLAT_TOOL_EXTRA",
]
