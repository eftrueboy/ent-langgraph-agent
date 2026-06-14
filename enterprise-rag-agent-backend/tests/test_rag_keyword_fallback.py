# -*- coding: utf-8 -*-
"""RAG 关键词降级检索。"""
import pytest

from rag.keyword_fallback import rank_documents, score_document

pytestmark = [pytest.mark.gate, pytest.mark.rag_smoke]


@pytest.mark.gate
def test_score_document_prefers_topic_terms():
    q = "年假有几天"
    high = score_document(q, "公司员工年假标准为每年 10 个工作日，需提前申请。")
    low = score_document(q, "报销流程需在 OA 提交发票。")
    assert high > low


@pytest.mark.gate
def test_rank_documents_returns_top_matches():
    docs = [
        "婚假 10 天",
        "年假 10 天，事假需审批",
        "考勤打卡制度",
    ]
    metas = [{"source": "a"}, {"source": "b"}, {"source": "c"}]
    ranked = rank_documents("年假有几天", docs, metas, k=2)
    assert len(ranked) >= 1
    assert "年假" in ranked[0].page_content


@pytest.mark.gate
def test_retriever_falls_back_on_embedding_error():
    from unittest.mock import AsyncMock, MagicMock, patch

    from rag.retriever import get_retriever

    retriever = get_retriever(k=3, top_k_rerank=3, top_k_search=10)
    retriever.vector_store = MagicMock()
    retriever.vector_store.asimilarity_search = AsyncMock(
        side_effect=ConnectionError("Connection error.")
    )
    fake_doc = MagicMock()
    fake_doc.page_content = "年假 10 天"
    fake_doc.metadata = {"source": "手册.pdf"}

    with patch(
        "rag.retriever.keyword_search_documents",
        return_value=[fake_doc],
    ):
        with patch(
            "rag.retriever.rerank_documents",
            new=AsyncMock(return_value=[fake_doc]),
        ):
            import asyncio

            result = asyncio.run(retriever.ainvoke("年假有几天"))
    assert len(result) == 1
