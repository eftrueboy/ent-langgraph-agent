# -*- coding: utf-8 -*-
"""强/弱 RAG Phrase 与制度咨询对象词（P0-3）。"""
from __future__ import annotations

import re
from typing import List, Optional

STRONG_RAG_PHRASES = [
    "什么流程", "怎么走", "怎么走流程", "应该怎么走",
    "怎么申请", "如何申请", "如何办理", "怎么办理",
    "需要什么流程", "需要什么材料", "需要什么手续", "需要什么",
    "制度是什么", "规定是什么", "政策是什么",
    "流程是什么", "手续是什么",
    "怎么请假", "如何请假", "怎么报销", "如何报销",
]

STRONG_RAG_REGEXES: List[re.Pattern] = [
    re.compile(r"(怎么|如何|怎样).*(?:流程|申请|办理|走)"),
    re.compile(r"(?:需要|走).*(?:什么|哪些).*(?:流程|手续|材料|步骤)"),
    re.compile(r"(?:如何|怎么|怎样).*(?:处理|办理|申请|走)"),
]

RAG_PHRASES = [
    "请假制度", "报销制度", "加班制度", "考勤制度",
    "请假规范", "报销规范", "加班规范",
    "请假标准", "报销标准",
    "请假流程说明", "报销流程说明", "加班流程说明", "审批流程说明",
    "请假流程", "报销流程", "审批流程", "加班流程",
    "年假有几天", "婚假有几天", "病假有几天", "事假有几天",
    "婚假多少天", "病假多少天", "事假多少天",
    "请假流程是什么", "请假规定是什么", "请假制度是什么",
    "报销流程是什么", "审批流程是什么",
]

KNOWLEDGE_OBJECTS = [
    "制度", "规范", "标准", "规定", "政策",
    "手册", "指南", "说明", "定义", "原则", "规则", "章程",
]

# 查公司制度（非查某人考勤记录）
ATTENDANCE_POLICY_PHRASES = (
    "考勤制度",
    "考勤规定",
    "考勤政策",
    "考勤办法",
    "考勤管理办法",
    "考勤管理",
)


def match_attendance_policy_inquiry(query: str) -> bool:
    """「考勤制度」等制度咨询 → RAG，不得走 query_attendance。"""
    q = (query or "").strip()
    if not q:
        return False
    for phrase in ATTENDANCE_POLICY_PHRASES:
        if phrase in q:
            return True
    if "考勤" in q and any(obj in q for obj in ("制度", "规定", "政策", "办法", "规范", "标准")):
        return True
    return False


def match_strong_rag_phrase(query: str) -> Optional[str]:
    """命中强 RAG Phrase 时返回匹配项，表示用户想了解流程/制度。"""
    if not query:
        return None
    for phrase in STRONG_RAG_PHRASES:
        if phrase in query:
            return phrase
    for pat in STRONG_RAG_REGEXES:
        m = pat.search(query)
        if m:
            return m.group(0)
    return None
