# -*- coding: utf-8 -*-
"""
阶段 A 子模块（ind-9）：模糊句 / 续问 / anchor 合并。

由 `dialogue_context` 统一编排；`services.vague_query` 仅 re-export 兼容旧路径。
"""
from __future__ import annotations

import logging
from typing import List, Optional

from services.intent.name_reply_hints import NAME_ASKING_HINTS, APPLICATION_TYPE_ASKING_HINTS
from services.intent.person_name import (
    EXACT_VAGUE_PHRASES,
    has_domain_hint,
    is_bare_person_name,
)

logger = logging.getLogger(__name__)

# 申请类型关键词映射（用于识别用户回复的申请类型）
APPLICATION_TYPE_KEYWORDS = {
    "请假": "leave",
    "年假": "leave",
    "病假": "leave",
    "事假": "leave",
    "婚假": "leave",
    "产假": "leave",
    "调休": "leave",
    "加班": "leave",
    "报销": "reimburse",
    "费用报销": "reimburse",
    "差旅报销": "reimburse",
    "出差报销": "reimburse",
    "调岗": "transfer",
    "离职": "resign",
}

FOLLOW_UP_MARKERS = ("呢", "吗", "那", "还有", "另外", "继续", "对了")

PERSON_FOLLOWUP_DOMAIN_MAP = {
    "考勤": "的考勤",
    "工资": "的工资",
    "薪资": "的薪资",
    "薪酬": "的薪酬",
    "请假": "的请假信息",
    "年假": "的年假",
    "信息": "的信息",
    "部门": "在哪个部门",
}

POLICY_CONTEXT_HINTS = (
    "婚假", "年假", "假期", "放假", "制度", "规定", "手册", "考勤",
    "请假", "休假", "结婚", "员工", "产假", "事假", "病假", "流程",
)


def is_name_response(query: str, history: List[dict]) -> bool:
    """检测当前回复是否是回答「姓名」问题的。"""
    if not history or len(history) < 2:
        return False

    last_assistant = ""
    for msg in reversed(history):
        if msg.get("role") == "assistant":
            last_assistant = msg.get("content") or ""
            break

    if not last_assistant:
        return False

    for hint in NAME_ASKING_HINTS:
        if hint in last_assistant.lower():
            return True

    return False


def _last_assistant_text(history: List[dict]) -> str:
    """获取上一轮 assistant 的回复文本。"""
    for msg in reversed(history):
        if msg.get("role") == "assistant":
            return (msg.get("content") or "").strip()
    return ""


def is_application_type_asking(last_assistant: str) -> bool:
    """检测上一轮助手是否在询问申请类型。"""
    if not last_assistant:
        return False
    for hint in APPLICATION_TYPE_ASKING_HINTS:
        if hint in last_assistant:
            return True
    return False


def detect_application_type(query: str) -> Optional[str]:
    """
    从用户回复中检测申请类型。

    Returns:
        "leave" / "reimburse" / "transfer" / "resign" 或 None
    """
    q = (query or "").strip()
    if not q:
        return None

    # 精确匹配
    if q in APPLICATION_TYPE_KEYWORDS:
        return APPLICATION_TYPE_KEYWORDS[q]

    # 子串匹配（优先长词匹配）
    for keyword, app_type in sorted(APPLICATION_TYPE_KEYWORDS.items(), key=lambda x: -len(x[0])):
        if keyword in q:
            return app_type

    return None


def is_application_type_response(query: str, history: Optional[List[dict]] = None) -> bool:
    """
    检测当前回复是否是对「请明确申请类型」的回复。

    条件：
    1. 上一轮助手询问了申请类型
    2. 当前 query 可检测出申请类型
    """
    history = history or []
    last_assistant = _last_assistant_text(history)

    if not is_application_type_asking(last_assistant):
        return False

    app_type = detect_application_type(query)
    if app_type:
        logger.info(
            "application_type_response_detected",
            extra={"query": query, "app_type": app_type},
        )
        return True

    return False


def is_contextual_follow_up(query: str, history: List[dict]) -> bool:
    """检测是否是承接上下文的续问。"""
    if not history or len(history) < 2:
        return False

    q = query.strip()

    if is_name_response(q, history):
        logger.debug("contextual_followup_name_response", extra={"query": q})
        return True

    if len(q) <= 10:
        last_assistant = ""
        for msg in reversed(history):
            if msg.get("role") == "assistant":
                last_assistant = msg.get("content") or ""
                break

        if len(last_assistant) >= 60:
            if any(m in q for m in FOLLOW_UP_MARKERS):
                if any(h in last_assistant for h in POLICY_CONTEXT_HINTS):
                    return True

    return False


def merge_person_anchor_with_followup(
    anchor: str, query: str, known_names: Optional[List[str]] = None
) -> Optional[str]:
    """姓名 anchor +「考勤」等短域词 →「赵七的考勤」。"""
    a = (anchor or "").strip()
    q = (query or "").strip()
    if not a or not q or not is_bare_person_name(a, known_names):
        return None
    suffix = PERSON_FOLLOWUP_DOMAIN_MAP.get(q)
    if suffix:
        return f"{a}{suffix}"
    if has_domain_hint(q) and len(q) <= 8:
        return f"{a}，{q}"
    return None


def is_vague_query(query: str, history: Optional[List[dict]] = None) -> bool:
    """
    判断是否应直接返回引导语（不进入 Planner / RAG）。

    【判断原则】
    1. 绝对不依赖 query 长度做判断！短词可能有明确意图
    2. 优先检测是否有业务域信号（has_domain_hint）
    3. 只有在没有任何域信号时，才考虑是否为 vague
    """
    query = query.strip()
    if not query:
        return True

    if query in EXACT_VAGUE_PHRASES:
        return True

    history = history or []

    # 【修复】申请类型回复优先检测（第1步）
    if is_application_type_response(query, history):
        logger.debug("vague_query_bypassed_application_type", extra={"query": query})
        return False

    # 【修复】有业务域信号 → 绝对不视为 vague
    if has_domain_hint(query):
        logger.debug("vague_query_bypassed_domain_hint", extra={"query": query})
        return False

    # 【修复】姓名回复 → 不视为 vague
    if is_name_response(query, history):
        logger.debug("vague_query_bypassed_name_response", extra={"query": query})
        return False

    # 【修复】续问 → 不视为 vague
    if is_contextual_follow_up(query, history):
        logger.debug("vague_query_bypassed_contextual", extra={"query": query})
        return False

    # 【删除】绝对不允许用长度判断意图！这是小学生代码
    # if len(query) <= 2: ...

    # 只有在没有任何业务域信号时，才检查是否为纯人名
    # 纯人名（如"赵六"）在上下文续问中被处理，这里只是兜底
    if is_bare_person_name(query):
        return False

    # 无法确定意图 → vague
    return True
