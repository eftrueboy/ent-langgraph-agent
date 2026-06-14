# -*- coding: utf-8 -*-
"""P3：Embedding 原型句 — 流程咨询 SEARCH 与 submit 分离"""
import sys

sys.stdout.reconfigure(encoding="utf-8")

from services.intent.embedding_config import get_prototype_texts
from services.intent.embedding_fallback import (
    INTENT_PROTOTYPES,
    resolve_with_embedding,
)
from services.intent.models import IntentResult, QueryType, ConfidenceLevel, RuleScore


def test_prototype_text_separation():
    search_lines = get_prototype_texts()["SEARCH"]
    submit_lines = get_prototype_texts()["submit_leave_approval"]
    search = INTENT_PROTOTYPES["SEARCH"]
    submit = INTENT_PROTOTYPES["submit_leave_approval"]
    assert "请假流程" in search and "怎么申请" in search
    assert "制度" in search
    assert len(search_lines) >= 5
    for phrase in ("请假流程", "制度", "怎么申请", "如何办理"):
        assert any(phrase in line for line in search_lines), phrase
        assert not any(phrase in line for line in submit_lines), phrase
    for phrase in ("帮我请", "提交", "办理请假"):
        assert any(phrase in line for line in submit_lines), phrase
    print("OK: 原型句文本分离")


def test_process_inquiry_blocked_from_submit_override():
    """中置信度且流程咨询：不被 Embedding 改成 submit。"""
    medium = IntentResult(
        query_type=QueryType.RAG_QUERY,
        primary_intent=None,
        confidence=0.5,
        confidence_level=ConfidenceLevel.MEDIUM,
        rule_scores=RuleScore(rag_score=2.0, tool_score=1.5, action_score=1.0, gap=0.5),
    )
    q = "请假流程制度怎么申请"
    updated, note, extra = resolve_with_embedding(q, medium)
    assert updated.query_type == QueryType.RAG_QUERY, (updated.query_type, note)
    assert "流程咨询" in note or "流程咨询" in " ".join(updated.reasoning)
    print("OK:", q, "->", note)


if __name__ == "__main__":
    test_prototype_text_separation()
    test_process_inquiry_blocked_from_submit_override()
    print("P3 Embedding 原型测试通过")
