# -*- coding: utf-8 -*-
from services.intent import classify_intent, QueryType, ConfidenceLevel


def test_marriage_process_rag_high():
    r = classify_intent("结婚如何处理")
    assert r.query_type == QueryType.RAG_QUERY
    assert r.confidence_level == ConfidenceLevel.HIGH
    assert r.confidence >= 0.85


def test_strong_rag_regex_ruhe_chuli():
    from services.intent.rules_config import match_strong_rag_phrase

    assert match_strong_rag_phrase("结婚如何处理") is not None
