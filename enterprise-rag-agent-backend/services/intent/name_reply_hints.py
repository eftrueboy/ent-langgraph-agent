# -*- coding: utf-8 -*-
"""助手索要姓名时的关键词（vague_query / classifier_pending 共用，P3-15）。"""
from __future__ import annotations

# 子串匹配：上一轮 assistant 含任一词则本轮短回复可视为补姓名
NAME_ASKING_HINTS = (
    "请问您是谁",
    "您的姓名",
    "告诉我您的姓名",
    "请告诉我姓名",
    "是谁",
    "哪位",
    "请问是",
    "需要知道",
    "请提供姓名",
    "什么名字",
    "姓名",
)

# 助手索要申请类型时的关键词
APPLICATION_TYPE_ASKING_HINTS = (
    "请明确",
    "申请类型",
    "具体申请",
    "什么类型",
    "哪种申请",
    "请说明",
    "需要提交",
    "请告知",
    "请选择",
    "是哪种",
)
