# -*- coding: utf-8 -*-
"""Embedding 服务不可用时的关键词检索降级。"""
from __future__ import annotations

import logging
import re
from typing import List, Sequence, Tuple

from langchain_core.documents import Document

from services.rag_query_expand import expand_search_query, topic_match_terms

logger = logging.getLogger(__name__)

_CJK = re.compile(r"[\u4e00-\u9fa5]{2,}")


_TOPIC_IN_QUERY: Tuple[re.Pattern[str], ...] = (
    re.compile(r"年假"),
    re.compile(r"婚假"),
    re.compile(r"病假"),
    re.compile(r"事假"),
    re.compile(r"产假"),
    re.compile(r"陪产假"),
    re.compile(r"调休"),
    re.compile(r"报销"),
    re.compile(r"考勤"),
    re.compile(r"薪资|工资"),
    re.compile(r"员工手册"),
)


def _query_terms(query: str) -> List[str]:
    """从原问 + 规则扩展词提取检索词。"""
    expanded = expand_search_query(query)
    terms: List[str] = []
    seen = set()

    def _add(term: str) -> None:
        term = (term or "").strip()
        if len(term) >= 2 and term not in seen:
            seen.add(term)
            terms.append(term)

    for pat in _TOPIC_IN_QUERY:
        m = pat.search(query)
        if m:
            _add(m.group(0))

    for chunk in re.split(r"[\s，,、；;]+", expanded):
        _add(chunk)
    for m in _CJK.finditer(query):
        _add(m.group(0))
        text = m.group(0)
        if len(text) > 2:
            for i in range(len(text) - 1):
                _add(text[i : i + 2])
    for t in topic_match_terms(query):
        _add(t)
    return terms


def score_document(query: str, content: str) -> float:
    """按关键词命中计分（长词权重更高）。"""
    text = content or ""
    if not text:
        return 0.0
    score = 0.0
    for term in _query_terms(query):
        if term in text:
            score += max(len(term), 2)
    return score


def rank_documents(
    query: str,
    documents: Sequence[str],
    metadatas: Sequence[dict],
    k: int,
) -> List[Document]:
    """对候选文档按关键词相关度排序。"""
    scored: List[Tuple[float, int, Document]] = []
    for idx, (content, meta) in enumerate(zip(documents, metadatas)):
        s = score_document(query, content)
        if s <= 0:
            continue
        scored.append((s, idx, Document(page_content=content, metadata=dict(meta or {}))))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [doc for _, _, doc in scored[:k]]


def keyword_search_documents(query: str, k: int = 20) -> List[Document]:
    """
    不调用 Embedding：直接从 Chroma 读出全部片段做关键词匹配。
    """
    from rag.vector_store import get_vector_store

    vs = get_vector_store()
    coll = vs._collection
    data = coll.get(include=["documents", "metadatas"])
    docs = data.get("documents") or []
    metas = data.get("metadatas") or [{}] * len(docs)
    if not docs:
        return []
    ranked = rank_documents(query, docs, metas, k)
    if ranked:
        logger.debug(
            "keyword_fallback_hit",
            extra={"query": query[:50], "hit_count": len(ranked), "k": k},
        )
    return ranked
