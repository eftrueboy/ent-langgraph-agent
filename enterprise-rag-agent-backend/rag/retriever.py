import asyncio
import logging
from typing import List

import httpx

from rag.vector_store import get_vector_store
from rag.reranker import rerank_documents
from rag.keyword_fallback import keyword_search_documents
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def get_retriever(
    k: int | None = None,
    top_k_rerank: int | None = None,
    top_k_search: int | None = None,
):
    """获取带 Rerank 功能的检索器。参数为 None 时从 Config 读取默认值。"""
    from config import Config

    k = k if k is not None else Config.RETRIEVER_K
    top_k_rerank = top_k_rerank if top_k_rerank is not None else Config.RETRIEVER_TOP_K_RERANK
    top_k_search = top_k_search if top_k_search is not None else Config.RETRIEVER_TOP_K_SEARCH
    vector_store = get_vector_store()

    class RerankRetriever:
        """自定义带 Rerank 的检索器"""
        def __init__(self, vector_store, top_k_search, top_k_rerank):
            self.vector_store = vector_store
            self.top_k_search = top_k_search
            self.top_k_rerank = top_k_rerank

        async def ainvoke(self, query: str):
            """异步检索 + Rerank"""
            try:
                docs = await self.vector_store.asimilarity_search(
                    query, k=self.top_k_search
                )
            except (httpx.HTTPError, OSError, ValueError) as exc:
                logger.warning(
                    "retriever_vector_search_failed",
                    extra={
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:200],
                        "fallback": "keyword",
                    },
                )
                docs = keyword_search_documents(query, k=self.top_k_search)
            if not docs:
                return []

            reranked_docs = await rerank_documents(query, docs, self.top_k_rerank)
            return reranked_docs

        def invoke(self, query: str):
            """同步检索 + Rerank (用于向后兼容)"""
            try:
                docs = self.vector_store.similarity_search(
                    query, k=self.top_k_search
                )
            except (httpx.HTTPError, OSError, ValueError) as exc:
                logger.warning(
                    "retriever_vector_search_failed_sync",
                    extra={
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:200],
                        "fallback": "keyword",
                    },
                )
                docs = keyword_search_documents(query, k=self.top_k_search)
            if not docs:
                return []

            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)

            return loop.run_until_complete(rerank_documents(query, docs, self.top_k_rerank))

    return RerankRetriever(vector_store, top_k_search, top_k_rerank)
