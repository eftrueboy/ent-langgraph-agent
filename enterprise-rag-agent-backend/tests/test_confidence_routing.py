# -*- coding: utf-8 -*-
"""置信度闭环单元测试（不依赖外部模型服务）"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

from unittest.mock import patch, MagicMock

from services.intent import classify_intent, apply_confidence_routing, ConfidenceLevel, QueryType
from services.intent.confidence_routing import apply_confidence_routing as route_fn
from services.intent import embedding_fallback as emb_mod
from services.intent import llm_arbitration as llm_mod


def test_high_skips_escalation():
    result = classify_intent("请假流程是什么")
    assert result.confidence_level == ConfidenceLevel.HIGH
    updated, meta = route_fn(result, "请假流程是什么")
    assert meta["confidence_resolved_by"] == "rules"
    assert updated.query_type == QueryType.RAG_QUERY


def test_medium_embedding_override():
    from services.intent.models import IntentResult, RuleScore

    result = IntentResult(
        query_type=QueryType.RAG_QUERY,
        primary_intent=None,
        confidence=0.5,
        confidence_level=ConfidenceLevel.MEDIUM,
        rule_scores=RuleScore(rag_score=3.0, tool_score=2.0, action_score=0.0, gap=1.0),
    )

    from services.intent.embedding_fallback import EmbeddingScoreResult, EmbeddingScoreRow

    from services.intent.embedding_config import get_prototype_texts

    labels = list(get_prototype_texts().keys())
    rows = [
        EmbeddingScoreRow(label=label, score=0.9 if label == "query_salary" else 0.2)
        for label in labels
    ]
    fake_scored = EmbeddingScoreResult(
        query="张三的情况",
        rule_key="SEARCH",
        scores=rows,
        best_label="query_salary",
        best_score=0.9,
        second_score=0.2,
        margin=0.7,
    )

    with patch.object(emb_mod, "score_query_prototypes", return_value=fake_scored):
        updated, note, _emb = emb_mod.resolve_with_embedding("张三的情况", result)
    assert "embedding_override" in note
    assert updated.primary_intent == "query_salary"


def test_low_llm_schema_invalid():
    """LLM schema 错误降级为 ASK_USER；clarify_thought 由 confidence_routing 从 llm_clarify 写入。"""
    from services.intent.models import IntentResult, RuleScore

    input_ir = IntentResult(
        query_type=QueryType.RAG_QUERY,
        confidence=0.1,
        confidence_level=ConfidenceLevel.LOW,
        rule_scores=RuleScore(rag_score=0.5, tool_score=0.3, action_score=0.2, gap=0.2),
    )
    degraded_meta = {
        "degraded_code": "schema_invalid",
        "llm_latency_ms": 0,
        "llm_clarify": "请说明要查什么",
    }
    intent_upgraded = IntentResult(
        query_type=QueryType.LOW_CONFIDENCE,
        confidence=0.1,
        confidence_level=ConfidenceLevel.LOW,
        rule_scores=RuleScore(),
    )
    # patch 目标：confidence_routing 中本地导入的引用
    with patch(
        "services.intent.confidence_routing.arbitrate_with_llm",
        return_value=(
            intent_upgraded, "ASK_USER",
            "请说明要查什么", "llm_schema_invalid",
            degraded_meta,
        ),
    ):
        _, meta = route_fn(input_ir, "帮我看看")
    assert meta.get("confidence_resolved_by") == "llm_schema_invalid"
    assert meta.get("clarify_source") == "llm_schema_invalid"
    assert (meta.get("clarify_thought") or "").strip()


def test_low_llm_ask_user():
    """LLM 仲裁 ask_user：clarify_thought 由 confidence_routing 从 llm_clarify 写入。"""
    from services.intent.models import IntentResult, RuleScore

    low = IntentResult(
        query_type=QueryType.RAG_QUERY,
        confidence=0.1,
        confidence_level=ConfidenceLevel.LOW,
        rule_scores=RuleScore(rag_score=0.5, tool_score=0.3, action_score=0.2, gap=0.2),
    )
    llm_meta = {
        "llm_clarify": "请说明查制度还是查员工数据",
        "degraded_code": "ok",
        "llm_latency_ms": 50,
    }
    with patch(
        "services.intent.confidence_routing.arbitrate_with_llm",
        return_value=(
            low, "ASK_USER", "请说明查制度还是查员工数据", "llm_ask_user", llm_meta
        ),
    ):
        _, meta = route_fn(low, "帮我看看")
    assert meta.get("confidence_resolved_by") == "llm_ask_user"
    assert "查制度" in (meta.get("clarify_thought") or "")
    assert meta.get("clarify_source") == "llm_ask_user"


def test_apply_low_integration():
    """规则层 LOW_CONFIDENCE 直接 ASK_USER，不调用 LLM。"""
    from services.intent.models import IntentResult, RuleScore
    low = IntentResult(
        query_type=QueryType.LOW_CONFIDENCE,
        confidence=0.0,
        confidence_level=ConfidenceLevel.LOW,
        reasoning=["需澄清:vague"],
        rule_scores=RuleScore(),
    )
    _, meta = route_fn(low, "帮我看看")
    assert meta["confidence_resolved_by"] == "rules:clarify"
    from services.planning import plan_from_intent

    plan = plan_from_intent(low, meta, query="帮我看看", record_trace=False)
    assert plan["action"] == "ASK_USER"


if __name__ == "__main__":
    test_high_skips_escalation()
    test_medium_embedding_override()
    test_low_llm_ask_user()
    test_apply_low_integration()
    print("All confidence routing tests passed.")
