# -*- coding: utf-8 -*-
"""
专名/姓名判定（单源）。

供 vague_query、classify_core、classifier_pending 共用，避免
「is_bare_person_name vs extract_bare_name」两套规则漂移。
"""
from __future__ import annotations

import re
from typing import List, Optional

from services.intent.rules_config import needs_search, needs_tool_call

# 与 classify_core.NAME_STOPWORDS 对齐
NAME_STOPWORDS = frozenset({
    "我的", "你的", "他的", "哪个", "哪些",
    "最近", "本周", "本月", "今年", "上周", "昨天", "今天", "明天",
})

EXACT_VAGUE_PHRASES = frozenset({
    "帮我查一下", "帮我查", "查一下", "查查看", "看看",
    "帮我", "请问", "你好", "您好", "hi", "hello",
    "在吗", "在不在", "干嘛", "干什么", "什么",
    "?", "？", "。", "，", "、",
})

_BARE_NAME_PATTERNS = (
    re.compile(r"^[\u4e00-\u9fa5]{2,4}$"),
    re.compile(r"^[\u4e00-\u9fa5]{1,3}\d{1,4}$"),
    re.compile(r"^[\u4e00-\u9fa5]{1,4}[a-zA-Z]\d{0,3}$"),
)


def normalize_short_query(query: str) -> str:
    """去掉首尾空白与句末标点（与 split_query 剥标点行为对齐）。"""
    return (query or "").strip().rstrip("？?。!！").strip()


def has_domain_hint(query: str) -> bool:
    """制度/工具域信号（单源：rules_config.routing_signals）。"""
    return needs_search(query) or needs_tool_call(query)


def is_bare_person_name(
    query: str, known_names: Optional[List[str]] = None
) -> bool:
    """
    纯 2~4 字中文专名（如「赵七」「王五」），非制度/工具域词。
    含「放假」等子串的一律否。
    """
    q = normalize_short_query(query)
    if not re.fullmatch(r"[\u4e00-\u9fa5]{2,4}", q):
        return False
    if q in NAME_STOPWORDS or q in EXACT_VAGUE_PHRASES:
        return False
    if has_domain_hint(q):
        return False
    if known_names and q in known_names:
        return True
    return True


def extract_bare_name(
    query: str, known_names: Optional[List[str]] = None
) -> Optional[str]:
    """解析纯姓名或「我是张三」「刘7」式短回复。"""
    q = (query or "").strip()
    if not q:
        return None
    m = re.match(r"^(?:我是|我叫)(.+)$", q)
    if m:
        inner = m.group(1).strip()
        if inner and len(inner) <= 20 and not has_domain_hint(inner):
            return inner
    normalized = normalize_short_query(q)
    for pat in _BARE_NAME_PATTERNS:
        if pat.fullmatch(normalized) and not has_domain_hint(normalized):
            if is_bare_person_name(normalized, known_names) or pat != _BARE_NAME_PATTERNS[0]:
                return normalized if pat == _BARE_NAME_PATTERNS[0] else q.strip()
    if is_bare_person_name(q, known_names):
        return normalize_short_query(q)
    return None
