# -*- coding: utf-8 -*-
"""强 Tool Phrase、工具查询关键词与路由工具信号（P0-3）。"""
from __future__ import annotations

import re
from typing import Dict, List

STRONG_TOOL_PHRASES = [
    "帮我提交", "帮我申请", "帮我请假",
    "帮提交", "帮提交申请",
    "顺便帮提交", "顺便提交", "顺便帮申请",
    "发起审批", "创建工单",
]

ACTION_KEYWORDS = [
    "今天请假", "明天请假",
    "请假", "请个假", "请个假吧",
]

ATTENDANCE_KEYWORDS = ["考勤", "打卡", "出勤", "迟到", "早退", "缺勤"]
SALARY_KEYWORDS = ["工资", "薪资", "薪酬", "收入"]
DEPARTMENT_KEYWORDS = ["部门", "在哪个部门"]
LEAVE_STATUS_PATTERNS = [
    "请假记录",
    "请假审批",
    "请假情况",
    "请假信息",
    "休假信息",
    "请假了吗",
    "请过假",
    "审批状态",
    "审批进度",
    "审批情况",
    "我的审批",
    "待审批",
    "待审批信息",
    "待审批记录",
]
LEAVE_CONTEXT_KEYWORDS = [
    "请假", "休假", "年假", "病假", "事假", "婚假", "产假", "陪产假",
]

TOOL_KEYWORDS: Dict[str, List[str]] = {
    "attendance": ATTENDANCE_KEYWORDS,
    "salary": SALARY_KEYWORDS,
    "department": DEPARTMENT_KEYWORDS,
    "leave_status": LEAVE_STATUS_PATTERNS,
}

RUNTIME_OBJECTS = [
    "申请单", "审批状态", "请假记录", "加班记录",
    "工资", "薪资", "薪酬", "收入",
    "考勤", "打卡", "出勤", "迟到", "早退", "缺勤",
    "部门", "职位", "邮箱",
]

PERSONAL_LEAVE_REGEX = re.compile(
    r"[\u4e00-\u9fa5]{2,4}"
    r"[的之]?"
    r"(?:年假|婚假|病假|事假|休假)"
    r"(?:还有|剩余|剩下)?"
    r"[^\u4e00-\u9fa5]*"
    r"(?:多少天|几天|多少)"
)

ROUTING_TOOL_PATTERNS: List[re.Pattern] = [
    re.compile(r"查询.*的信息"),
    re.compile(r"查.*的信息"),
    re.compile(r".*的工资"),
    re.compile(r".*的薪资"),
    re.compile(r".*的考勤"),
    re.compile(r".*在哪个部门"),
    re.compile(r".*的部门"),
    re.compile(r".*请假"),
    re.compile(r".*休假"),
    re.compile(r"提交.*审批"),
    re.compile(r"迟到了"),
    re.compile(r".*的请假记录"),
    re.compile(r".*请假记录"),
    re.compile(r".*请假情况"),
    re.compile(r".*请假信息"),
    re.compile(r".*请假了吗"),
    re.compile(r".*请假过吗"),
]

ROUTING_FLAT_TOOL_EXTRA = frozenset(
    {"打卡", "工资", "薪资", "员工信息", "请假", "休假", "审批", "迟到", "缺勤"}
)


def match_employee_leave_inquiry(query: str) -> bool:
    """「张三的请假信息/记录/情况」等 → get_approval_status（非制度 RAG）。"""
    q = (query or "").strip()
    if not q:
        return False
    for pat in (
        # 标准格式
        r"[\u4e00-\u9fa5]{2,4}的请假(?:信息|记录|情况|审批|状态)",
        # 带"年假"前缀
        r"[\u4e00-\u9fa5]{2,4}的年假(?:信息|记录|情况|审批|状态)",
        # "帮我查看/查询" 开头格式
        r"(?:帮我|请帮我|帮我)(?:查看|查询|看|查).*?[\u4e00-\u9fa5]{2,4}的(?:年假|请假)(?:信息|记录|情况|审批|状态)?",
        r"(?:帮我|请帮我|帮我)(?:查看|查询|看|查).*?(?:年假|请假)(?:信息|记录|情况|审批|状态)?",
        # 询问格式
        r"[\u4e00-\u9fa5]{2,4}(?:最近|本周|本月|今年)?请假了吗",
        r"[\u4e00-\u9fa5]{2,4}请过假",
        r"[\u4e00-\u9fa5]{2,4}的待审批",
        r"[\u4e00-\u9fa5]{2,4}(?:的)?(?:请假)?待审批信息",
        r"[\u4e00-\u9fa5]{2,4}(?:的)?(?:请假)?待审批记录",
    ):
        if re.search(pat, q):
            return True
    return False


def match_employee_info_inquiry(query: str) -> bool:
    """「查询张三的信息」等员工档案查询 → query_employee_info。"""
    q = (query or "").strip()
    if not q:
        return False
    if "员工信息" in q:
        return True
    for pat in ROUTING_TOOL_PATTERNS[:2]:
        if pat.search(q):
            return True
    return False


def match_strong_tool_phrase(query: str):
    """命中强 Tool Phrase 时返回匹配项，表示用户要执行操作。"""
    if not query:
        return None
    for phrase in STRONG_TOOL_PHRASES:
        if phrase in query:
            return phrase
    return None


def flat_tool_keywords() -> frozenset:
    """TOOL_KEYWORDS 展平 + 路由补充词（单源）。"""
    base = {kw for group in TOOL_KEYWORDS.values() for kw in group}
    return frozenset(base | ROUTING_FLAT_TOOL_EXTRA)
