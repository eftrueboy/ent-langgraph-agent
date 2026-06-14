# -*- coding: utf-8 -*-
"""
旧 Planner 路由规则（P1-5 自 services/planner_rules.py 迁入）。

现网规则单源：`services.intent.rules_config`。
本模块仅供本目录 `planner_service.py` / `planner_guardrail.py` 参考，勿在生产代码中 import。
"""
from __future__ import annotations

import re
from typing import Tuple

from services.intent.rules_config.routing import needs_search, needs_tool_call

__all__ = [
    "needs_search",
    "needs_tool_call",
    "is_mixed_query",
    "is_clear_tool_instruction",
    "apply_direct_answer_guardrail",
    "TOOL_KEYWORDS",
    "TOOL_PATTERNS",
]

TOOL_KEYWORDS = [
    "打卡", "工资", "薪资", "员工信息",
    "请假", "休假", "审批", "迟到", "缺勤",
]

TOOL_PATTERNS = [
    r"查询.*的信息",
    r"查.*的信息",
    r".*的工资",
    r".*的薪资",
    r".*的考勤",
    r".*在哪个部门",
    r".*的部门",
    r".*请假",
    r".*休假",
    r"提交.*审批",
    r"迟到了",
    r".*的请假记录",
    r".*请假记录",
    r".*请假情况",
    r".*请假了吗",
    r".*请假过吗",
]


def is_mixed_query(query: str) -> bool:
    """[legacy] 混合问题：工具 + 检索或多工具。"""
    from services.intent.rules_config import is_process_inquiry, match_strong_tool_phrase

    if is_process_inquiry(query) and not match_strong_tool_phrase(query):
        return False
    return needs_tool_call(query) and needs_search(query)


def is_clear_tool_instruction(query: str) -> Tuple[bool, str]:
    """[legacy] 是否为明确的工具调用指令。"""
    from services.intent.rules_config import is_process_inquiry, match_strong_tool_phrase

    if is_process_inquiry(query):
        return False, ""
    m = match_strong_tool_phrase(query)
    if m:
        return True, m
    policy_patterns = [
        r".*流程", r".*规定", r".*制度", r".*政策",
        r".*怎么.*请假", r".*如何.*请假", r".*几天", r".*多少天",
    ]
    for pattern in policy_patterns:
        if re.search(pattern, query):
            return False, ""
    if needs_tool_call(query) and not needs_search(query):
        return True, "tool_hint"
    return False, ""


def apply_direct_answer_guardrail(query: str, action: str) -> Tuple[str, str]:
    """[legacy] DIRECT_ANSWER 护栏。"""
    if (action or "").upper() != "DIRECT_ANSWER":
        return action, ""
    if needs_search(query) or needs_tool_call(query):
        return "SEARCH", "问题需要检索或查询业务数据，已转为知识库检索。"
    return action, ""
