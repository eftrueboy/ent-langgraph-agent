# -*- coding: utf-8 -*-
"""RAG 检索词规则扩展（Query Rewrite 不可用时的兜底）。"""
from __future__ import annotations

import re
from typing import Iterable, List, Sequence, Tuple

from langchain_core.documents import Document

# (query 命中正则, 追加检索词)
_TOPIC_EXPANSIONS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"报销"), "报销流程 报销制度 报销标准 费用报销 所需材料 审批 OA"),
    (re.compile(r"婚假|结婚|产假|陪产假|育儿假"), "婚假 产假 休假制度 假期 天数 申请流程"),
    (re.compile(r"病假|事假|年假|调休"), "请假 休假制度 假期 申请流程 审批"),
    (re.compile(r"员工手册"), "员工手册 领取 发放 获取 入职"),
)


def expand_search_query(query: str) -> str:
    """按业务主题扩展检索词；无命中则原样返回。"""
    extra: List[str] = []
    for pattern, expansion in _TOPIC_EXPANSIONS:
        if pattern.search(query):
            extra.append(expansion)
    if not extra:
        return query
    return f"{query} {' '.join(extra)}"


def topic_match_terms(query: str) -> List[str]:
    """从用户问题提取需在检索结果中出现的主题词（用于相关性校验）。"""
    terms: List[str] = []
    if re.search(r"报销", query):
        terms.extend(["报销", "费用报销"])
    if re.search(r"婚假|结婚", query):
        terms.extend(["婚假", "结婚"])
    if re.search(r"病假|事假|年假|调休|请假", query):
        terms.extend(["请假", "休假", "假期"])
    return terms


def docs_match_topic(docs: Sequence[Document], terms: Iterable[str]) -> bool:
    """检索结果是否包含与问题相关的主题词。"""
    term_list = list(terms)
    if not term_list or not docs:
        return bool(docs) or not term_list
    for doc in docs:
        text = doc.page_content or ""
        if any(t in text for t in term_list):
            return True
    return False


def merge_docs(primary: Sequence[Document], secondary: Sequence[Document], limit: int) -> List[Document]:
    """按内容去重合并两路检索结果。"""
    seen = set()
    merged: List[Document] = []
    for doc in list(primary) + list(secondary):
        key = (doc.metadata.get("source"), doc.page_content[:200])
        if key in seen:
            continue
        seen.add(key)
        merged.append(doc)
        if len(merged) >= limit:
            break
    return merged
