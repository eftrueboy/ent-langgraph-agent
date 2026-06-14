import json
import logging

import httpx

from config import Config
from rag.retriever import get_retriever
from rag.generator import format_docs
from constants import (
    QUERY_REWRITE_TIMEOUT,
    QUERY_REWRITE_MAX_TOKENS,
    REWRITE_MAX_LENGTH,
)
from services.rag_query_expand import (
    docs_match_topic,
    expand_search_query,
    merge_docs,
    topic_match_terms,
)

logger = logging.getLogger(__name__)

QUERY_REWRITE_URL = f"{Config.QUERY_REWRITE_URL}/chat/completions"
retriever = get_retriever()


def _compose_search_query(original: str, rewritten: str) -> str:
    """合并 Rewrite 结果与规则扩展词。"""
    expanded = expand_search_query(original)
    if rewritten == original:
        return expanded
    if expanded == original:
        return rewritten
    return f"{rewritten} {expanded[len(original):].strip()}".strip()


async def rewrite_query(query: str, history: list):
    """
    调用 Query Rewrite 服务优化检索词
    :param query: 用户原始问题
    :param history: 对话历史
    :return: 优化后的查询词
    """
    logger.info("rag_rewrite_started", extra={"query": query[:120]})
    try:
        rewrite_prompt = f"""你是一个专业的企业知识库查询优化助手。
请根据用户的原始问题和对话历史，将问题改写为更精准、更适合向量检索的关键词组合。
要求：
1. 如果是简单问题，直接提炼关键词。
2. 如果有上下文关联，请结合上下文。
3. 只输出优化后的查询词，不要解释。
4. 如果用户问"XX在哪里/怎么获取/如何领取/发放"，请将重写词扩展为"XX 获取 领取 发放 位置"等近义形式。
   例如："员工手册在哪里" -> "员工手册 领取 发放 获取 位置 入职报到"
       "病假条怎么开" -> "病假条 如何 申请 开具"

原始问题：{query}
对话历史：{json.dumps(history, ensure_ascii=False)}"""

        async with httpx.AsyncClient(timeout=QUERY_REWRITE_TIMEOUT, trust_env=False) as client:
            response = await client.post(
                QUERY_REWRITE_URL,
                json={
                    "model": "Qwen3-1.7B",
                    "messages": [{"role": "user", "content": rewrite_prompt}],
                    "temperature": 0.1,
                    "max_tokens": QUERY_REWRITE_MAX_TOKENS,
                },
            )
            response.raise_for_status()
            res = response.json()
            rewritten_raw = res["choices"][0]["message"]["content"].strip()

            rewritten = rewritten_raw
            if "改写结果：" in rewritten_raw:
                rewritten = rewritten_raw.split("改写结果：")[-1].strip()
            elif "改写结果:" in rewritten_raw:
                rewritten = rewritten_raw.split("改写结果:")[-1].strip()

            if (
                len(rewritten) > REWRITE_MAX_LENGTH
                or "你是一个" in rewritten
                or "专业的" in rewritten
            ):
                rewritten = query

            logger.info(
                "rag_rewrite_succeeded",
                extra={"query": query[:120], "rewritten": rewritten[:120]},
            )
            return rewritten
    except (httpx.HTTPError, KeyError, ValueError, json.JSONDecodeError) as exc:
        logger.warning(
            "rag_rewrite_failed",
            extra={"error_type": type(exc).__name__, "error": str(exc)[:200]},
        )
        return query


async def retrieve_docs_core(original_query: str, search_query: str, history: list):
    """
    向量检索核心（不含 Query Rewrite；由 rewrite_query 节点或 retrieve_docs 调用）。
    """
    if search_query != original_query:
        logger.info(
            "rag_search_query_rewritten",
            extra={"original": original_query[:120], "search": search_query[:120]},
        )

    logger.info("rag_retrieve_started", extra={"query": search_query[:120]})
    try:
        docs = await retriever.ainvoke(search_query)
    except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
        logger.warning(
            "rag_retrieve_failed_keyword_fallback",
            extra={"error_type": type(exc).__name__, "error": str(exc)[:200]},
        )
        from rag.keyword_fallback import keyword_search_documents

        docs = keyword_search_documents(search_query, k=RETRIEVER_K * 4)

    topic_terms = topic_match_terms(original_query)
    if topic_terms and not docs_match_topic(docs, topic_terms):
        fallback_query = expand_search_query(original_query)
        if fallback_query != search_query:
            logger.info(
                "rag_retrieve_second_pass_started",
                extra={"fallback_query": fallback_query[:120]},
            )
            try:
                fallback_docs = await retriever.ainvoke(fallback_query)
            except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
                logger.warning(
                    "rag_retrieve_second_pass_keyword_fallback",
                    extra={"error_type": type(exc).__name__, "error": str(exc)[:200]},
                )
                from rag.keyword_fallback import keyword_search_documents

                fallback_docs = keyword_search_documents(
                    fallback_query, k=RETRIEVER_K * 4
                )
            docs = merge_docs(fallback_docs, docs, RETRIEVER_K)

    logger.info("rag_retrieve_succeeded", extra={"doc_count": len(docs)})

    context = format_docs(docs)

    sources = []
    source_mapping = {}
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "未知")
        sources.append(source)
        source_mapping[f"文档{i}"] = source
        source_mapping[f"文档 {i}"] = source

    return context, sources, source_mapping


async def retrieve_docs(query: str, history: list):
    """
    完整 RAG 检索（含 Rewrite；LangGraph 主链路请用 rewrite_query 节点 + retrieve_docs_core）。
    """
    rewritten = await rewrite_query(query, history)
    final_search_query = _compose_search_query(query, rewritten)
    try:
        from services.intent_trace import trace_stage

        trace_stage(
            "rag_rewrite",
            original=query,
            rewritten=rewritten,
            final_query=final_search_query,
        )
    except (OSError, ValueError, TypeError) as exc:
        logger.warning(
            "rag_rewrite_trace_failed",
            extra={"error_type": type(exc).__name__, "error": str(exc)[:200]},
        )
    return await retrieve_docs_core(query, final_search_query, history)
