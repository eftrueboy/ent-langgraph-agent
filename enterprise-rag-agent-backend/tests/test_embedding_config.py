# -*- coding: utf-8 -*-
"""ind-8：Embedding 配置与阈值门控（离线）"""
from unittest.mock import patch

from services.intent.embedding_config import (
    get_prototype_texts,
    get_thresholds,
    load_embedding_config,
)
from services.intent.embedding_fallback import (
    INTENT_PROTOTYPES,
    passes_similarity_gate,
    score_query_prototypes,
)
from services.intent.models import IntentResult, QueryType, ConfidenceLevel, RuleScore


def test_prototype_yaml_loaded():
    texts = get_prototype_texts()
    assert "SEARCH" in texts
    assert "submit_leave_approval" in texts
    assert len(texts["SEARCH"]) >= 5
    assert len(texts["submit_leave_approval"]) >= 4
    assert "请假流程" in " ".join(texts["SEARCH"])
    assert "帮我请" in " ".join(texts["submit_leave_approval"])
    for phrase in ("请假流程", "怎么申请", "制度"):
        blob = " ".join(texts["SEARCH"])
        assert phrase in blob
    submit_blob = " ".join(texts["submit_leave_approval"])
    for phrase in ("请假流程", "制度", "怎么申请"):
        assert phrase not in submit_blob


def test_legacy_merged_export():
    assert INTENT_PROTOTYPES["SEARCH"]
    assert "submit_leave_approval" in INTENT_PROTOTYPES


def test_passes_similarity_gate():
    th = {"sim_threshold": 0.42, "sim_margin": 0.06, "leave_submit_min_score": 0.65}
    assert passes_similarity_gate("q", "SEARCH", 0.5, 0.1, th)
    assert not passes_similarity_gate("q", "SEARCH", 0.4, 0.1, th)
    assert passes_similarity_gate(
        "帮我请三天年假", "submit_leave_approval", 0.66, 0.01, th
    )


def test_score_query_prototypes_mock():
    medium = IntentResult(
        query_type=QueryType.RAG_QUERY,
        primary_intent=None,
        confidence=0.5,
        confidence_level=ConfidenceLevel.MEDIUM,
        rule_scores=RuleScore(rag_score=2.0, tool_score=1.5, action_score=0.0, gap=0.5),
    )
    texts = get_prototype_texts()
    dim = 8
    # query + all prototype sentences
    flat_count = 1 + sum(len(texts[k]) for k in texts)

    def fake_embed(batch):
        vecs = []
        for i, _ in enumerate(batch):
            v = [0.0] * dim
            v[i % dim] = 1.0
            vecs.append(v)
        return vecs, 1.0

    # Build per-label vectors for score path
    labels = list(texts.keys())
    pv = {}
    offset = 1
    for label in labels:
        n = len(texts[label])
        pv[label] = [[0.0] * dim for _ in range(n)]
        for j in range(n):
            pv[label][j][(offset + j) % dim] = 1.0
        offset += n

    with patch("services.intent.embedding_fallback._embed_texts", side_effect=fake_embed):
        scored = score_query_prototypes("测试", medium, prototype_vectors=pv)
    assert scored is not None
    assert scored.best_label in labels
