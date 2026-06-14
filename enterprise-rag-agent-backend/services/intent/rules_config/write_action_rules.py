# -*- coding: utf-8 -*-
"""请假/报销写操作语境、模糊提交、无域提交判定（P0-3）。"""
from __future__ import annotations

import re
from typing import List, Optional

from .rag_phrases import match_strong_rag_phrase
from .tool_phrases import (
    ACTION_KEYWORDS,
    LEAVE_CONTEXT_KEYWORDS,
    PERSONAL_LEAVE_REGEX,
    match_strong_tool_phrase,
)

AMBIGUOUS_LEAVE_EXACT = frozenset({
    # 疑问句（需追问是「查制度」还是「帮提交」）
    "能请假吗",
    "可以请假吗",
    "能请个假吗",
    "能请假不",
    "可以请假不",
})

AMBIGUOUS_LEAVE_REGEXES: List[re.Pattern] = [
    re.compile(r"^(?:能|可以)请(?:个)?假(?:吗|不)?$"),
]

# 已指明费用类型或金额 → 提交报销（非「报销流程/制度」咨询）
_REIMBURSE_EXPENSE_RE = re.compile(
    r"(?:差旅费|交通费|餐费|办公用品|其他|差旅|交通|餐饮|办公)"
)
_REIMBURSE_AMOUNT_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:元|块|人民币|rmb)?", re.I)
_REIMBURSE_SUBMIT_VERB_RE = re.compile(r"(?:我想|我要|帮(?:我|忙)?|请).{0,16}报销")


def is_reimbursement_context(query: str) -> bool:
    """句中含报销业务对象。"""
    q = query or ""
    return "报销" in q or "费用报销" in q


def match_reimburse_submit_intent(query: str) -> bool:
    """
    用户要代为提交报销（走 submit_reimbursement 工具 + 多轮补槽 / DAG）。

    例：「我想报销，帮我提交一下」「帮我把报销单提交了」
    """
    q = (query or "").strip()
    if not is_reimbursement_context(q):
        return False
    if match_strong_tool_phrase(q):
        return True
    if re.search(r"帮(?:我|忙)?(?:提交|申请|办理).{0,8}报销", q):
        return True
    if re.search(r"报销.{0,8}帮(?:我|忙)?(?:提交|申请)", q):
        return True
    if _REIMBURSE_SUBMIT_VERB_RE.search(q) and (
        _REIMBURSE_AMOUNT_RE.search(q) or _REIMBURSE_EXPENSE_RE.search(q)
    ):
        return True
    if "报销" in q and _REIMBURSE_EXPENSE_RE.search(q) and _REIMBURSE_AMOUNT_RE.search(q):
        return True
    return False


def has_reimburse_action_context(query: str, context: Optional[str] = None) -> bool:
    """是否已指明报销类提交语境（才允许路由 submit_reimbursement）。"""
    if is_reimbursement_context(query):
        return True
    ctx = (context or "").strip()
    q = (query or "").strip()
    if ctx and ctx != q and is_reimbursement_context(ctx):
        if match_strong_tool_phrase(q) or re.search(
            r"(?:帮|顺便)?(?:提交|申请)", q
        ):
            return True
    return False


def _query_has_leave_domain(q: str) -> bool:
    """句中出现请假业务域信号。"""
    from ..handlers.leave_handler import is_leave_submit_request

    text = (q or "").strip()
    if not text:
        return False
    if is_leave_submit_request(text):
        return True
    if re.search(r"请\s*\d+\s*天", text):
        return True
    for kw in ACTION_KEYWORDS:
        if kw in text:
            return True
    for kw in (*LEAVE_CONTEXT_KEYWORDS, "调休"):
        if kw in text:
            return True
    if re.search(r"(?:请假|休假).{0,6}(?:审批|工单|申请)", text):
        return True
    return False


def has_leave_action_context(query: str, context: Optional[str] = None) -> bool:
    """
    是否已指明请假类提交语境（才允许路由 submit_leave_approval）。

    强 Tool Phrase 单独出现（如「帮我提交」「顺便帮提交」）不算；
    但若整句含请假域（如「年假余额，顺便帮提交」），子句可继承语境。
    """
    if _query_has_leave_domain(query):
        return True
    ctx = (context or "").strip()
    q = (query or "").strip()
    if ctx and ctx != q and _query_has_leave_domain(ctx):
        if match_strong_tool_phrase(q) or re.search(
            r"(?:帮|顺便)?(?:提交|申请)", q
        ):
            return True
    return False


def match_unscoped_submit_intent(
    query: str, context: Optional[str] = None
) -> Optional[str]:
    """
    提交/申请类操作但未指明可执行的业务域 → 必须澄清，禁止默认工具。

    Returns:
        澄清原因码；None 表示已有明确域或不是提交类表述。
    """
    q = (query or "").strip()
    if not q:
        return None
    if match_reimburse_submit_intent(q) or has_reimburse_action_context(q, context=context):
        return None
    if not match_strong_tool_phrase(q):
        return None
    if has_leave_action_context(q, context=context):
        return None
    return "ambiguous_generic_submit"


def match_ambiguous_action_intent(query: str) -> Optional[str]:
    """
    模糊操作意图：用户提到请假/办事但未说明「查制度」还是「帮我办」。

    命中后应走 LOW_CONFIDENCE → ASK_USER，而非默认 RAG。
    """
    q = (query or "").strip()
    if not q:
        return "empty"
    unscoped = match_unscoped_submit_intent(q)
    if unscoped:
        return unscoped
    if match_strong_rag_phrase(q) or match_strong_tool_phrase(q):
        return None
    if re.search(r"请\d+天假", q):
        return None
    if PERSONAL_LEAVE_REGEX.search(q):
        return None
    for kw in ACTION_KEYWORDS:
        if kw in q:
            return None
    if q in AMBIGUOUS_LEAVE_EXACT:
        return "ambiguous_leave"
    for pat in AMBIGUOUS_LEAVE_REGEXES:
        if pat.fullmatch(q):
            return "ambiguous_leave"
    return None
