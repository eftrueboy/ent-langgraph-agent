# -*- coding: utf-8 -*-
"""RAG-02：制度问答多轮续问（「结婚怎么办？」→「放假呢？」）。"""
from __future__ import annotations

import pytest

from services.intent import classify_intent, QueryType
from services.intent.dialogue_context import (
    merge_contextual_rag_query,
    resolve_before_classify,
)
from services.intent.classifier_pending import resolve_contextual_rag_followup
from services.intent.splitter import split_query
from services.intent.person_name import is_bare_person_name
from services.vague_query import is_contextual_follow_up


def _marriage_history() -> list:
    assistant = (
        "根据公司制度，结婚后可享受以下权益及流程：\n"
        "1. **婚假天数**  \n"
        "   - 依法登记结婚的员工享有 **10天带薪婚假**  \n"
        "   - 需在结婚登记之日起 **1年内休完**  \n"
        "2. **请假流程**  \n"
        "   - 登录 OA 系统 → 流程中心 → 请假申请 → 新建申请  \n"
        "答案来源：人事/员工休假管理制度.txt"
    )
    return [
        {"role": "user", "content": "结婚怎么办？"},
        {"role": "assistant", "content": assistant},
    ]


@pytest.mark.gate
def test_fangjia_ne_not_bare_person_name():
    assert is_bare_person_name("放假呢") is False
    assert is_bare_person_name("放假呢？") is False


@pytest.mark.gate
def test_split_query_fangjia_preserves_semantics():
    parts = split_query("放假呢？")
    assert parts == ["放假呢"]


@pytest.mark.gate
def test_contextual_follow_up_detected():
    history = _marriage_history()
    assert is_contextual_follow_up("放假呢？", history) is True


@pytest.mark.gate
def test_merge_contextual_rag_query():
    history = _marriage_history()
    combined = merge_contextual_rag_query("放假呢？", history)
    assert "结婚" in combined
    assert "放假" in combined


@pytest.mark.gate
def test_resolve_contextual_rag_followup():
    history = _marriage_history()
    result = resolve_contextual_rag_followup("放假呢？", history)
    assert result is not None
    assert result.query_type == QueryType.RAG_QUERY
    assert result.primary_intent is None
    assert "承接制度语境" in " ".join(result.reasoning or [])


@pytest.mark.gate
def test_resolve_before_classify_merges_effective_query():
    history = _marriage_history()
    prep = resolve_before_classify("放假呢？", history=history)
    assert prep.intent_result is None
    assert prep.contextual_merged is True
    assert "结婚" in prep.effective_query
    assert "放假" in prep.effective_query


@pytest.mark.gate
def test_marriage_then_fangjia_classify_intent():
    history = _marriage_history()
    result = classify_intent("放假呢？", history=history)
    assert result.query_type == QueryType.RAG_QUERY
    assert result.primary_intent is None
    assert result.slots.get("name") != "放假呢"
