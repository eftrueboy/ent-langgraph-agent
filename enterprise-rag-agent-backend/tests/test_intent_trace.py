# -*- coding: utf-8 -*-
"""ind-9：结构化意图日志"""
import json

from services.intent.models import (
    ConfidenceLevel,
    IntentResult,
    QueryType,
    RuleScore,
)
from services.intent_trace import (
    begin_intent_trace,
    finish_intent_trace,
    get_last_trace,
    parse_resolved_bucket,
    record_classifier_resolution,
    trace_embedding_stage,
)


def test_parse_resolved_bucket():
    assert parse_resolved_bucket("rules") == "rules"
    assert parse_resolved_bucket("rules:clarify") == "rules"
    assert parse_resolved_bucket("embedding_agree:x") == "embedding"
    assert parse_resolved_bucket("embedding_blocked:流程") == "embedding_blocked"
    assert parse_resolved_bucket("llm_ask_user") == "llm"


def test_intent_trace_lifecycle():
    begin_intent_trace("sess-1", "张三工资多少")
    ir = IntentResult(
        query_type=QueryType.TOOL_QUERY,
        primary_intent="query_salary",
        confidence=0.55,
        confidence_level=ConfidenceLevel.MEDIUM,
        rule_scores=RuleScore(rag_score=1.0, tool_score=2.0, action_score=0.0, gap=1.0),
    )
    meta = {"confidence_resolved_by": "embedding_agree:与规则一致(query_salary)"}
    route = {"intent": "query_salary", "params": {"name": "张三"}, "missing_fields": []}
    record_classifier_resolution(ir, meta, route)
    record = finish_intent_trace()
    assert record is not None
    assert record["resolved_by"].startswith("embedding")
    assert record["route_intent"] == "query_salary"
    assert record["trace_id"]

    last = get_last_trace("sess-1")
    assert last["trace_id"] == record["trace_id"]

    line = json.dumps(record, ensure_ascii=False)
    assert "INTENT_TRACE" not in line
    assert "resolved_by" in line


def test_embedding_trace_stage_fields():
    begin_intent_trace("sess-emb", "测试")

    class _Scored:
        best_label = "SEARCH"
        best_score = 0.72
        margin = 0.15
        rule_key = "query_salary"
        latency_ms = 42.5

    trace_embedding_stage(_Scored(), note="embedding_agree:test", latency_ms=42.5)
    record = finish_intent_trace()
    assert record["embedding_score"] == 0.72
    assert record["embedding_latency_ms"] == 42.5
    assert any(s["stage"] == "embedding" for s in record["stages"])
