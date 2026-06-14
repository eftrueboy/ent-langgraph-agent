# -*- coding: utf-8 -*-
"""模糊意图澄清文案（P0-3）。"""
from __future__ import annotations

from typing import Optional

from .write_action_rules import match_ambiguous_action_intent, match_unscoped_submit_intent

CLARIFICATION_LEAVE = (
    "您是想知道请假流程和制度，还是要我帮您提交请假申请？"
    "若需提交，请说明请假类型、开始日期和天数。"
)

CLARIFICATION_GENERIC = (
    "我还不太确定您的具体需求。"
    "请说明是要查公司制度/流程，还是某位员工的考勤、薪资、请假等信息？"
)

CLARIFICATION_REIMBURSE_SUBMIT = (
    "您想提交报销申请吗？请说明费用类型和金额（例如：差旅费 500 元），"
    "并告知您的姓名；助手可代为提交报销单。"
    "如需了解报销流程、所需材料或审批步骤，可以直接问我「报销流程是什么」。"
)

CLARIFICATION_GENERIC_SUBMIT = (
    "您要提交哪类申请？当前助手可代为提交请假申请或报销申请。"
    "若需请假，请说明请假类型、开始日期和天数（例如：帮我请 3 天年假，从下周一）。"
    "若需报销，请说明费用类型和金额（例如：我想报销差旅费 500 元）。"
    "也可直接问我「报销流程是什么」或「请假流程是什么」。"
)


def get_clarification_message(query: str, reason: Optional[str] = None) -> str:
    """根据模糊类型生成向用户澄清的文案。"""
    if reason == "no_reimburse_context":
        return CLARIFICATION_REIMBURSE_SUBMIT
    if reason == "ambiguous_generic_submit" or match_unscoped_submit_intent(query) == "ambiguous_generic_submit":
        return CLARIFICATION_GENERIC_SUBMIT
    if reason in ("no_leave_submit_context", "unknown_tool", "not_a_tool"):
        return CLARIFICATION_GENERIC_SUBMIT
    if reason == "ambiguous_leave" or match_ambiguous_action_intent(query) == "ambiguous_leave":
        return CLARIFICATION_LEAVE
    return CLARIFICATION_GENERIC
