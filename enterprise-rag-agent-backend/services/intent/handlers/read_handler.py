# -*- coding: utf-8 -*-
"""
读工具处理器基类 + 具体实现。

【设计思路】
读工具（查询类）与写工具（提交类）不同：
- 不需要复杂的参数解析（日期、天数等）
- 主要是按姓名/ID 查询
- 澄清话术相对简单，可以统一处理

【扩展方式】
新增读工具时，继承 BaseReadToolHandler，设置 tool_name 和 required_slots，
如需自定义追问话术，覆写 clarification_question()。
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

from config import Config

from .base_handler import BaseToolHandler
from services.slot_schema import (
    _load_known_names,
    canonical_name_missing,
    get_person_name,
    has_person_name,
    is_likely_person_name,
    is_name_field,
    missing_includes_name,
)

# 读工具通用的姓名前缀/后缀模式（与具体工具无关的通用提取）
_READ_NAME_PATTERNS = [
    # "张三的年假" / "李四的婚假" / "王五的病假"
    re.compile(r"([\u4e00-\u9fa5]{2,4})的年假"),
    re.compile(r"([\u4e00-\u9fa5]{2,4})的婚假"),
    re.compile(r"([\u4e00-\u9fa5]{2,4})的病假"),
    re.compile(r"([\u4e00-\u9fa5]{2,4})的考勤"),
    re.compile(r"([\u4e00-\u9fa5]{2,4})的工资"),
    re.compile(r"([\u4e00-\u9fa5]{2,4})在哪个部门"),
    re.compile(r"([\u4e00-\u9fa5]{2,4})(?:最近|本周|本月|今年)?请假了吗"),
    re.compile(r"([\u4e00-\u9fa5]{2,4})的请假(?:记录|情况|审批|信息)?"),
    re.compile(r"([\u4e00-\u9fa5]{2,4})请过假"),
    # "查询张三的信息" / "查李四的资料"
    re.compile(r"查询([\u4e00-\u9fa5]{2,4}?)(?:的)?信息"),
    re.compile(r"查([\u4e00-\u9fa5]{2,4}?)(?:的)?(?:信息|资料)"),
    # "张三审批状态" / "李四请假情况"
    re.compile(r"([\u4e00-\u9fa5]{2,4})审批(?:状态|进度|情况)"),
    re.compile(r"([\u4e00-\u9fa5]{2,4})请假(?:记录|情况|审批)"),
]

_NAME_STOPWORDS = frozenset({
    "我的", "你的", "他的", "哪个", "哪些",
    "最近", "本周", "本月", "今年", "上周", "昨天", "今天", "明天",
})


def _extract_read_name(query: str) -> Optional[str]:
    """读工具 Handler 通用姓名提取（优先级：NER > 已知员工库 > 正则）。"""
    logger = logging.getLogger(__name__)
    # L1: NER 优先（结果经过 is_likely_person_name 三重校验）
    if Config.GLINER_ENABLED:
        from services.intent.nlu.entities import extract_person

        ner_name = extract_person(query)
        logger.info(
            "[ReadHandler] extract_name query=%r ner_name=%r",
            query,
            ner_name,
        )
        if ner_name:
            likely = is_likely_person_name(ner_name)
            logger.info("[ReadHandler] is_likely_person_name(%r) = %r", ner_name, likely)
            if likely:
                logger.info("[ReadHandler] extract_name resolved_by=ner name=%r", ner_name)
                return ner_name
            else:
                logger.warning("[ReadHandler] NER name rejected by is_likely_person_name")

    # L2: 已知员工库匹配
    known = _load_known_names(None)
    logger.info(
        "[ReadHandler] extract_name fallback query=%r known_count=%d",
        query,
        len(known),
    )
    for name in sorted(known, key=len, reverse=True):
        if name in query:
            logger.info("[ReadHandler] extract_name resolved_by=known name=%r", name)
            return name
    # L3: 正则兜底（必须经员工库二次校验，否则返回 None → 触发追问）
    for pat in _READ_NAME_PATTERNS:
        m = pat.search(query)
        if m:
            name = m.group(1)
            if name not in _NAME_STOPWORDS and name in known:
                logger.info("[ReadHandler] extract_name resolved_by=regex name=%r", name)
                return name
            elif name not in _NAME_STOPWORDS:
                logger.info(
                    "[ReadHandler] extract_name regex=%r not in known employees, skipping",
                    name,
                )
    logger.info("[ReadHandler] extract_name not_found query=%r", query)
    return None


class BaseReadToolHandler(BaseToolHandler):
    """
    读工具处理器基类。

    【子类���需设置】
    - tool_name: 工具名称
    - required_slots: 必填槽位（通常包含 name 或 employee_name）
    - clarification_templates: 追问话术模板（可选）

    【自动实现】
    - parse_params(): 透传参数
    - missing_fields(): 检查姓名等必填槽位
    - clarification_question(): 按缺失槽位返回话术
    """

    # 子类覆写
    tool_name: str = ""
    required_slots: List[str] = ["name"]
    optional_slots: List[str] = []

    # 追问话术模板，key 为 slot 名
    clarification_templates: Dict[str, str] = {
        "name": "请问您想查询谁的信息？请告诉我姓名。",
        "employee_name": "请问您想查询谁的信息？请告诉我姓名。",
        "approval_id": "请问您要查询哪条审批记录？可以提供审批单号。",
    }

    def parse_params(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """解析查询参数（读工具直接透传）。"""
        params: Dict[str, Any] = {}

        # 姓名提取（Handler 专属逻辑）
        name = _extract_read_name(query)
        if name:
            params["name"] = name

        # 合并上下文已有参数（只取正式槽位，过滤内部辅助字段）
        if context:
            existing = context.get("params") or {}
            for key in self.required_slots + self.optional_slots:
                if key not in params and key in existing:
                    params[key] = existing[key]

    def extract_name_from_query(self, query: str) -> Optional[str]:
        """读工具 Handler 通用姓名提取。"""
        return _extract_read_name(query)

    def missing_fields(self, params: Dict[str, Any]) -> List[str]:
        """计算缺失的必填槽位。"""
        if not isinstance(params, dict):
            return [canonical_name_missing(self.tool_name)]

        missing = []
        for slot in self.required_slots:
            if is_name_field(slot):
                if not has_person_name(params):
                    missing.append(canonical_name_missing(self.tool_name))
            else:
                if not params.get(slot):
                    missing.append(slot)
        return missing

    def clarification_question(self, missing: List[str]) -> str:
        """
        根据缺失槽位生成追问话术。

        【优先级】
        1. 姓名缺失 → 追问姓名
        2. 其他必填槽位缺失 → 按模板返回
        3. 无模板 → 通用追问
        """
        if not missing:
            return f"请告诉我您想查询什么信息。"

        # 优先追问姓名
        if missing_includes_name(missing):
            return self.clarification_templates.get(
                canonical_name_missing(self.tool_name),
                self.clarification_templates.get("name", "请问您想查询谁的信息？"),
            )

        # 追问其他必填槽位
        for slot in missing:
            if slot in self.clarification_templates:
                return self.clarification_templates[slot]

        # 通用追问
        return f"请补充以下信息：{', '.join(missing)}，以便我帮您查询。"

    def validate(self, params: Dict[str, Any]) -> bool:
        """验证参数是否完整。"""
        if not isinstance(params, dict):
            return False
        missing = self.missing_fields(params)
        return len(missing) == 0

    def normalize_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """规范化参数（读工具通常不需要特殊处理）。"""
        return dict(params or {})

    def enrich_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """丰富参数（读工具通常不需要）。"""
        return dict(params or {})

    def merge_from_history(
        self,
        params: Dict[str, Any],
        history: Optional[List[dict]] = None,
    ) -> Dict[str, Any]:
        """从对话历史中恢复参数。"""
        merged = dict(params or {})
        if not history:
            return merged

        # 从历史中提取姓名
        for msg in reversed(history):
            if msg.get("role") != "user":
                continue
            content = (msg.get("content") or "").strip()
            if not content:
                continue
            # 简单启发式：如果包含"我"或上下文，尝试提取
            # 这里留给子类覆写或由意图层处理
            break

        return merged

    def merge_slot_from_reply(
        self,
        current: Dict[str, Any],
        query: str,
        history: Optional[List[dict]] = None,
    ) -> Dict[str, Any]:
        """将用户回复合并到当前参数。"""
        merged = dict(current)
        # 读工具简单处理：如果用户回复的是姓名，直接合并
        if has_person_name({"name": query}):
            from services.slot_schema import apply_person_name
            merged = apply_person_name(
                merged, query, tool_name=self.tool_name
            )
        return merged

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} tool={self.tool_name}>"


# ---------------------------------------------------------------------------
# 具体读工具 Handler
# ---------------------------------------------------------------------------

class ApprovalStatusHandler(BaseReadToolHandler):
    """查询请假审批状态处理器。"""
    tool_name: str = "get_approval_status"
    required_slots: List[str] = ["employee_name"]
    optional_slots: List[str] = ["approval_id"]

    clarification_templates: Dict[str, str] = {
        "employee_name": "请问您的名字叫什么？我想帮您查一下审批进度。",
        "approval_id": "请问您要查询哪条审批记录？可以提供审批单号。",
        "name": "请问您的名字叫什么？我想帮您查一下审批进度。",
    }


class AttendanceHandler(BaseReadToolHandler):
    """查询考勤记录处理器。"""
    tool_name: str = "query_attendance"
    required_slots: List[str] = ["name"]
    optional_slots: List[str] = ["date", "status"]

    clarification_templates: Dict[str, str] = {
        "name": "请问您想查谁的考勤记录？",
    }


class SalaryHandler(BaseReadToolHandler):
    """查询薪资处理器。"""
    tool_name: str = "query_salary"
    required_slots: List[str] = ["name"]

    clarification_templates: Dict[str, str] = {
        "name": "请问您想查询谁的工资？",
    }


class EmployeeInfoHandler(BaseReadToolHandler):
    """查询员工信息处理器。"""
    tool_name: str = "query_employee_info"
    required_slots: List[str] = ["name"]
    optional_slots: List[str] = ["employee_id"]

    clarification_templates: Dict[str, str] = {
        "name": "请问您想查询哪位员工的信息？",
        "employee_id": "请问员工 ID 是多少？",
    }


class LeaveBalanceHandler(BaseReadToolHandler):
    """查询年假余额处理器。"""
    tool_name: str = "query_leave_balance"
    required_slots: List[str] = ["employee_name"]

    clarification_templates: Dict[str, str] = {
        "employee_name": "请问您想查询谁的年假余额？",
        "name": "请问您想查询谁的年假余额？",
    }


# ---------------------------------------------------------------------------
# 导出
# ---------------------------------------------------------------------------

__all__ = [
    "BaseReadToolHandler",
    "ApprovalStatusHandler",
    "AttendanceHandler",
    "SalaryHandler",
    "EmployeeInfoHandler",
    "LeaveBalanceHandler",
]
