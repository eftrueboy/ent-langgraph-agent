# -*- coding: utf-8 -*-
"""vague_query / 护栏用 needs_search、needs_tool_call（P0-3）。"""
from __future__ import annotations

import re
from typing import List

from .rag_phrases import RAG_PHRASES, STRONG_RAG_PHRASES, KNOWLEDGE_OBJECTS
from .tool_phrases import (
    LEAVE_CONTEXT_KEYWORDS,
    PERSONAL_LEAVE_REGEX,
    ROUTING_TOOL_PATTERNS,
    flat_tool_keywords,
)

ROUTING_KNOWLEDGE_KEYWORDS: List[str] = list(
    dict.fromkeys(
        KNOWLEDGE_OBJECTS
        + LEAVE_CONTEXT_KEYWORDS
        + [
            "制度",
            "规定",
            "流程",
            "政策",
            "标准",
            "要求",
            "手册",
            "指南",
            "结婚",
            "婚嫁",
            "生育",
            "产假",
            "年假",
            "病假",
            "事假",
            "放假",
            "假期",
            "入职",
            "离职",
            "转正",
            "调岗",
            "晋升",
            "薪酬",
            "福利",
            "培训",
            "考核",
            "加班",
            "什么是",
            "怎么样",
            "如何",
            "怎么",
            "怎么办",
        ]
    )
)

ROUTING_LEAVE_DAYS_PATTERNS: List[re.Pattern] = [
    re.compile(r"婚假.*几天"),
    re.compile(r"产假.*几天"),
    re.compile(r"年假.*几天"),
    re.compile(r"病假.*几天"),
    re.compile(r"事假.*几天"),
    re.compile(r"假.*几天"),
    re.compile(r"假期.*几天"),
    re.compile(r"有.*几天"),
    re.compile(r"多少天$"),
    re.compile(r"几天$"),
]


def needs_tool_call(query: str) -> bool:
    """是否带有结构化数据/工具查询信号（vague_query / 护栏）。"""
    if not query:
        return False
    for kw in flat_tool_keywords():
        if kw in query:
            return True
    for pat in ROUTING_TOOL_PATTERNS:
        if pat.search(query):
            return True
    return False


def needs_search(query: str) -> bool:
    """是否带有制度/政策/流程类检索信号。"""
    if not query:
        return False
    for kw in ROUTING_KNOWLEDGE_KEYWORDS:
        if kw in query:
            return True
    for phrase in RAG_PHRASES:
        if phrase in query:
            return True
    for phrase in STRONG_RAG_PHRASES:
        if phrase in query:
            return True
    for pat in ROUTING_LEAVE_DAYS_PATTERNS:
        if pat.search(query):
            if re.search(r"请假\d+天", query) or re.search(r"帮.*请假", query):
                continue
            return True
    return False
