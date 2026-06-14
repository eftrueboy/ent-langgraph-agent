# -*- coding: utf-8 -*-
"""工具 + RAG 混合意图路由。"""
from services.intent import classify_intent, QueryType
from services.intent.confidence_routing import apply_confidence_routing
from services.planning import map_intent_to_route
from services.source_citation import normalize_answer_sources

QUERY = "张三的工资多少？另外婚假有几天"


def test_hybrid_intent_route():
    result = classify_intent(QUERY)
    assert result.query_type == QueryType.TOOL_QUERY
    assert result.primary_intent == "HYBRID"
    assert any(st.route == "tool" for st in result.sub_tasks)
    assert any(st.route == "rag" for st in result.sub_tasks)

    result2, meta = apply_confidence_routing(result, QUERY)
    assert meta["confidence_resolved_by"] == "rules:hybrid"
    assert result2.primary_intent == "HYBRID"

    route = map_intent_to_route(result2)
    assert route["intent"] == "HYBRID"
    assert route.get("execution_mode") == "hybrid"
    assert route.get("rag_tasks")
    assert route.get("sub_tasks")


def test_source_citation_normalize():
    sample = "答案来源：知识库检索结果（文档1、文档2、文档4）"
    mapping = {
        "文档1": "员工手册.pdf",
        "文档2": "员工手册.pdf",
        "文档4": "员工手册.pdf",
    }
    fixed = normalize_answer_sources(sample, mapping)
    assert "文档1" not in fixed
    assert fixed.endswith("（员工手册.pdf）")
