# -*- coding: utf-8 -*-
"""规则单源 contract：intent_rules 与 routing 导出一致。"""
from services.intent.rules_config import (
    needs_search,
    needs_tool_call,
    flat_tool_keywords,
    ROUTING_KNOWLEDGE_KEYWORDS,
    RAG_PHRASES,
    STRONG_RAG_PHRASES,
    ATTENDANCE_KEYWORDS,
    SALARY_KEYWORDS,
    TOOL_KEYWORDS,
)
from services.intent.rules_config.routing import needs_search as routing_search
from services.intent.rules_config.routing import needs_tool_call as routing_tool


def test_routing_reexport_same_callable():
    assert needs_search is routing_search
    assert needs_tool_call is routing_tool


def test_routing_smoke_samples():
    assert needs_search("婚假有几天") is True
    assert needs_search("请假流程是什么") is True
    assert needs_tool_call("张三的工资") is True
    assert needs_tool_call("李四考勤怎么样") is True
    assert needs_search("张三工资多少") is False or needs_tool_call("张三工资多少") is True


def test_flat_tool_keywords_cover_tool_groups():
    flat = flat_tool_keywords()
    for group in TOOL_KEYWORDS.values():
        for kw in group:
            assert kw in flat


def test_knowledge_keywords_include_rag_phrase_tokens():
    for phrase in RAG_PHRASES[:5]:
        assert any(kw in phrase for kw in ROUTING_KNOWLEDGE_KEYWORDS) or phrase in STRONG_RAG_PHRASES


def test_attendance_keyword_triggers_tool():
    for kw in ATTENDANCE_KEYWORDS[:2]:
        assert needs_tool_call(f"查一下{kw}记录")


def test_strong_rag_triggers_search():
    for phrase in STRONG_RAG_PHRASES[:3]:
        assert needs_search(f"关于{phrase}的问题") is True
