# -*- coding: utf-8 -*-
"""RAG 检索词规则扩展单测。"""
import pytest

from services.rag_query_expand import (
    docs_match_topic,
    expand_search_query,
    merge_docs,
    topic_match_terms,
)
from langchain_core.documents import Document

pytestmark = pytest.mark.rag_smoke


def test_expand_reimbursement_query():
    q = "我想报销，应该怎么走流程"
    expanded = expand_search_query(q)
    assert "报销流程" in expanded
    assert "报销制度" in expanded


def test_topic_match_terms_reimbursement():
    terms = topic_match_terms("报销怎么走")
    assert "报销" in terms


def test_docs_match_topic():
    docs = [Document(page_content="社会保险缴纳规则", metadata={"source": "a.pdf"})]
    assert not docs_match_topic(docs, ["报销"])
    docs_ok = [Document(page_content="费用报销需在 OA 提交", metadata={"source": "b.txt"})]
    assert docs_match_topic(docs_ok, ["报销"])


def test_merge_docs_dedup():
    d1 = Document(page_content="same content", metadata={"source": "a.txt"})
    d2 = Document(page_content="same content", metadata={"source": "a.txt"})
    d3 = Document(page_content="other", metadata={"source": "b.txt"})
    merged = merge_docs([d1], [d2, d3], limit=5)
    assert len(merged) == 2
