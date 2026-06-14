from typing import List

import httpx
from config import Config
from langchain_core.documents import Document
import logging

logger = logging.getLogger(__name__)


async def rerank_documents(query: str, docs, top_k: int = 5) -> List[Document]:
    """
    通过远程 Rerank 服务对检索到的文档进行重排序
    """
    if not docs:
        return []

    if len(docs) <= top_k:
        return docs

    try:
        doc_texts = [doc.page_content for doc in docs]

        payload = {
            "query": query,
            "documents": doc_texts,
            "top_k": top_k
        }

        async with httpx.AsyncClient(trust_env=False, timeout=60.0) as client:
            response = await client.post(Config.RERANKER_URL, json=payload)
            response.raise_for_status()
            result = response.json()

        reranked_results = result.get("data", result.get("results", []))

        text_to_doc = {doc.page_content: doc for doc in docs}

        reranked_docs = []
        for item in reranked_results[:top_k]:
            text = item.get("document") or item.get("text") or item.get("content")
            if text and text in text_to_doc:
                reranked_docs.append(text_to_doc[text])

        logger.debug(
            "rerank_completed",
            extra={"input_count": len(docs), "output_count": len(reranked_docs)},
        )

        if len(reranked_docs) == 0:
            logger.warning(
                "rerank_result_empty",
                extra={"query": query[:50], "top_k": top_k, "fallback": "top_k_docs"},
            )
            return docs[:top_k]

        return reranked_docs

    except (httpx.HTTPError, httpx.TimeoutException, OSError, ValueError, KeyError) as exc:
        logger.warning(
            "rerank_service_failed",
            extra={
                "error_type": type(exc).__name__,
                "error": str(exc)[:200],
                "fallback": "top_k_docs",
            },
        )
        return docs[:top_k]
