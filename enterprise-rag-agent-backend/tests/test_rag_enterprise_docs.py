# -*- coding: utf-8 -*-
"""向量库入库后检索 enterprise 语料（需 BGE + 已 ingest）。"""
from __future__ import annotations

import asyncio

import pytest

from rag.document_loader import list_ingest_files


def _vector_db_ready() -> bool:
    try:
        import chromadb
        from config import Config

        client = chromadb.PersistentClient(path=str(Config.VECTOR_DB_PATH))
        coll = client.get_or_create_collection("enterprise_knowledge")
        return coll.count() >= 5
    except Exception:
        return False


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _vector_db_ready(), reason="vector_db empty or unavailable"),
]


@pytest.mark.parametrize(
    "query,expected",
    [
        ("年假有几天", "10"),
        ("婚假有几天", "婚假"),
        ("报销流程是什么", "OA"),
        ("员工手册在哪", "手册"),
    ],
)
def test_vector_retrieval_hits_enterprise_docs(query: str, expected: str):
    from rag.retriever import get_retriever

    async def _run():
        retriever = get_retriever(k=3, top_k_rerank=3, top_k_search=10)
        docs = await retriever.ainvoke(query)
        assert docs, f"no docs for query: {query}"
        combined = "\n".join(d.page_content for d in docs)
        assert expected in combined, combined[:300]

    asyncio.get_event_loop().run_until_complete(_run())


def test_ingest_sources_include_leave_policy():
    names = {f.name for f in list_ingest_files()}
    assert "员工休假管理制度.txt" in names
