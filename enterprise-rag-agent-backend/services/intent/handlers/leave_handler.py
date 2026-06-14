# -*- coding: utf-8 -*-
"""
请假提交处理器。

【职责】
- 解析请假参数（天数、类型、日期）
- 计算缺失字段
- 生成追问话术
- 锚点句管理

【与旧代码的关系】
- 整合 leave_params.py 中的解析逻辑
- 整合 write_action_flow.py 中的请假相关函数
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

from config import Config

from .base_handler import BaseToolHandler, TOOL_SUBMIT_LEAVE
from .checkers import (
    is_leave_submit_request,
    is_leave_date_fragment,
    merge_leave_query_parts,
)
from services.slot_schema import (
    _load_known_names,
    canonical_name_missing,
    get_person_name,
    has_person_name,
    is_likely_person_name,
    missing_includes_name,
)

from services.intent.reference_date import now as ref_now


# ---------------------------------------------------------------------------
# 模式定义
# ---------------------------------------------------------------------------

_LEAVE_SUBMIT_PATTERNS: List[re.Pattern] = [
    re.compile(r"帮(?:我|忙)?请\s*\d+\s*天"),
    re.compile(r"帮(?:我|忙)?请\s*\d+\s*天(?:的)?(?:年|事|病|婚|产)?假"),
    re.compile(r"请\s*\d+\s*天(?:的)?(?:年|事|病|婚|产)?假"),
    re.compile(r"请(?:年|事|病|婚|产)?假\s*\d+\s*天"),
    re.compile(r"帮(?:我|忙)?(?:请|安排|提交).{0,12}(?:年假|病假|事假|婚假|产假)"),
    re.compile(r"(?:提交|申请).{0,8}(?:请假|休假)"),
    re.compile(r"发起.{0,4}请假.{0,4}审批"),
    re.compile(r"创建.{0,4}请假.{0,4}工单"),
    re.compile(r"申请.{0,4}(?:年|事|病|婚|产)?假\s*(?:两|二|\d+)\s*天"),
    re.compile(r"帮(?:我|忙)?申请.{0,6}(?:年假|病假|事假|婚假|产假)"),
    re.compile(r"^(?:今天|明天)请假$"),
]

DATE_FRAGMENT = re.compile(
    r"^(?:从|自)?(?:下)?(?:周|星期)[一二三四五六日天]|"
    r"^(?:从|自)?(?:明|后)天|"
    r"^(?:从|自)?\d{4}[-/年]\d{1,2}|"
    r"^\d{1,2}月\d{1,2}日?"
)

LEAVE_TYPE_ALIASES = {
    "年假": "年假",
    "年休假": "年假",
    "病假": "病假",
    "事假": "事假",
    "婚假": "婚假",
    "产假": "产假",
    "陪产假": "陪产假",
}

_CN_DAY_MAP = {"两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

def is_leave_submit_request(query: str) -> bool:
    """判断是否为请假提交请求（已迁移至 checkers.py）。"""
    from .checkers import is_leave_submit_request as _f
    return _f(query)


def is_leave_date_fragment(part: str) -> bool:
    """判断是否为请假日期片段（已迁移至 checkers.py）。"""
    from .checkers import is_leave_date_fragment as _f
    return _f(part)


def merge_leave_query_parts(parts: List[str]) -> List[str]:
    """将「帮我请3天年假」与「从下周一」等时间片段合并为一句（已迁移至 checkers.py）。"""
    from .checkers import merge_leave_query_parts as _f
    return _f(parts)


def _next_weekday(weekday: int) -> str:
    """下一个指定 weekday（0=周一）的日期 YYYY-MM-DD。"""
    today = ref_now()
    delta = (weekday - today.weekday()) % 7
    if delta == 0:
        delta = 7
    return (today + timedelta(days=delta)).strftime("%Y-%m-%d")


def _parse_start_date(query: str) -> Optional[str]:
    """从查询中解析开始日期。"""
    q = query
    if "下下周一" in q or "下下个周一" in q:
        d = datetime.strptime(_next_weekday(0), "%Y-%m-%d") + timedelta(days=7)
        return d.strftime("%Y-%m-%d")
    if "下周一" in q or "下星期一" in q or "下个周一" in q:
        return _next_weekday(0)
    if "下周二" in q:
        return _next_weekday(1)
    if "下周三" in q:
        return _next_weekday(2)
    if "下周四" in q:
        return _next_weekday(3)
    if "下周五" in q:
        return _next_weekday(4)
    if "明天" in q:
        return (ref_now() + timedelta(days=1)).strftime("%Y-%m-%d")
    if "后天" in q:
        return (ref_now() + timedelta(days=2)).strftime("%Y-%m-%d")
    m = re.search(r"(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})", q)
    if m:
        y, mo, d = m.groups()
        return f"{y}-{int(mo):02d}-{int(d):02d}"
    m = re.search(r"(\d{1,2})月(\d{1,2})日?", q)
    if m:
        mo, d = int(m.group(1)), int(m.group(2))
        year = ref_now().year
        try:
            dt = datetime(year, mo, d)
            if dt.date() < ref_now().date():
                dt = datetime(year + 1, mo, d)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            logger.debug("日期解析失败: query=%r", query[:50])
    return None


def ensure_leave_end_date(params: Dict[str, Any]) -> Dict[str, Any]:
    """有 start_date + days 时自动推算 end_date。"""
    out = dict(params or {})
    if out.get("end_date"):
        return out
    days = out.get("days")
    start = out.get("start_date")
    if not days or not start:
        return out
    try:
        start_dt = datetime.strptime(str(start), "%Y-%m-%d")
        end_dt = start_dt + timedelta(days=int(days) - 1)
        out["end_date"] = end_dt.strftime("%Y-%m-%d")
    except (ValueError, TypeError):
        logger.debug("end_date 推导失败: start=%r days=%r", start, days)
    return out


def parse_leave_params(query: str) -> Dict[str, Any]:
    """解析请假参数。"""
    params: Dict[str, Any] = {}
    m = re.search(r"(\d+)\s*天", query)
    if m:
        params["days"] = int(m.group(1))
    else:
        m_cn = re.search(r"(两|二|三|四|五|六|七|八|九|十)\s*天", query)
        if m_cn:
            params["days"] = _CN_DAY_MAP.get(m_cn.group(1))
        elif query.strip().isdigit():
            # 纯数字回复（如"2"）视为 days
            params["days"] = int(query.strip())
    for key, canonical in LEAVE_TYPE_ALIASES.items():
        if key in query:
            params["leave_type"] = canonical
            break
    start = _parse_start_date(query)
    if start:
        params["start_date"] = start
    params = ensure_leave_end_date(params)

    # 清洗姓名中的日期片段（「从下周一」等误提取）
    name = params.get("name") or ""
    name_cleaned = re.sub(r"^[从自]\s*", "", name).strip()
    if name_cleaned and DATE_FRAGMENT.match(name_cleaned):
        params.pop("name", None)

    return params


# ---------------------------------------------------------------------------
# LeaveHandler 实现
# ---------------------------------------------------------------------------

_LEAVE_NAME_PATTERNS = [
    # "事假，孙七" / "年假，张三" — 类型后接姓名
    re.compile(r"(?:事假|年假|病假|婚假|产假|陪产假|丧假|调休)[，,]\s*([\u4e00-\u9fa5]{2,4})"),
    # "请年假的张三" / "请事假的孙七"
    re.compile(r"请(?:年假|病假|事假|婚假|产假|陪产假|丧假|调休)(?:的)?([\u4e00-\u9fa5]{2,4})"),
    # "帮张三请假" / "帮孙七请年假"
    re.compile(r"帮(?:我)?([\u4e00-\u9fa5]{2,4})(?:请(?:假|年假|病假|事假|婚假|产假|陪产假|丧假|调休)|代)"),
    # "代张三请假" / "代孙七提交年假申请"
    re.compile(r"代([\u4e00-\u9fa5]{2,4})(?:请(?:假|年假|病假|事假|婚假|产假|陪产假|丧假|调休)|提交)"),
]


def _extract_leave_name(query: str) -> Optional[str]:
    """LeaveHandler 专属姓名提取（NER 候选 + 员工库兜底）。"""
    from services.intent.nlu.entities import extract_person

    ner_name = extract_person(query)
    if ner_name and is_likely_person_name(ner_name):
        return ner_name
    return None


class LeaveHandler(BaseToolHandler):
    """
    请假提交处理器。

    【槽位定义】
    - required_slots: 必填槽位（姓名、类型、天数、开始日期）
    - optional_slots: 选填槽位（结束日期、说明）

    【状态流转】
    1. 解析参数 → parse_params()
    2. 计算缺失 → missing_fields()
    3. 生成追问 → clarification_question()
    4. 验证参数 → validate()
    """

    tool_name: str = TOOL_SUBMIT_LEAVE
    required_slots: List[str] = [
        "employee_name",
        "leave_type",
        "days",
        "start_date",
    ]
    optional_slots: List[str] = [
        "end_date",
        "description",
    ]

    # 追问话术模板
    CLARIFICATION_TEMPLATES = {
        "employee_name": "请问您是谁？请告诉我您的姓名（例如：我是张三）。",
        "leave_type": "请问您想请什么类型的假？（年假/事假/病假/婚假等）",
        "days": "请问您想请几天假？",
        "start_date": "请问您想从哪天开始请假？（例如：下周一）",
    }

    def parse_params(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        params = parse_leave_params(query)

        # 姓名提取（Handler 专属逻辑）
        name = _extract_leave_name(query)
        if name:
            params["employee_name"] = name

        # 从上下文合并已有参数（只取正式槽位，过滤内部辅助字段）
        if context:
            existing = context.get("params") or {}
            for key in self.required_slots + self.optional_slots:
                if key not in params and key in existing:
                    params[key] = existing[key]
            params = ensure_leave_end_date(params)

        return params

    def extract_name_from_query(self, query: str) -> Optional[str]:
        """LeaveHandler 专属姓名提取。"""
        return _extract_leave_name(query)

    def missing_fields(self, params: Dict[str, Any]) -> List[str]:
        """
        计算请假缺失的必填槽位。

        【优先级】
        1. 姓名单独追问
        2. 类型
        3. 天数
        4. 开始日期
        """
        if not isinstance(params, dict):
            return [canonical_name_missing(self.tool_name)]
        missing = []
        if not has_person_name(params):
            missing.append(canonical_name_missing(self.tool_name))
        if not params.get("leave_type"):
            missing.append("leave_type")
        if not params.get("days"):
            missing.append("days")
        if not params.get("start_date"):
            missing.append("start_date")
        return missing

    def clarification_question(self, missing: List[str]) -> str:
        """
        根据缺失槽位生成追问话术。

        Args:
            missing: 缺失的槽位列表

        Returns:
            str: 追问话术
        """
        if not missing:
            return "请告诉我您的请假信息。"

        # 按优先级追问第一个缺失槽位
        for slot in ["employee_name", "leave_type", "days", "start_date"]:
            if slot in missing:
                return self.CLARIFICATION_TEMPLATES.get(
                    slot,
                    f"请补充{slot}信息。"
                )

        return "请告诉我您的请假信息。"

    def validate(self, params: Dict[str, Any]) -> bool:
        """
        验证请假参数是否完整有效。

        Args:
            params: 槽位字典

        Returns:
            bool: 是否有效
        """
        # 必须有姓名
        if not has_person_name(params):
            return False

        # 必须有类型
        if not params.get("leave_type"):
            return False

        # 必须有天数
        days = params.get("days")
        if not days or not isinstance(days, (int, float)) or days <= 0:
            return False

        # 必须有开始日期
        if not params.get("start_date"):
            return False

        return True

    def normalize_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        规范化请假参数。

        - 确保 leave_type 为标准值
        - 确保 days 为整数
        """
        out = dict(params)

        # 规范化请假类型
        leave_type = out.get("leave_type")
        if leave_type and leave_type in LEAVE_TYPE_ALIASES:
            out["leave_type"] = LEAVE_TYPE_ALIASES[leave_type]

        # 规范化天数
        days = out.get("days")
        if days is not None:
            try:
                out["days"] = int(float(days))
            except (ValueError, TypeError):
                logger.debug("days 规范化失败: days=%r", days)

        return out

    def enrich_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        丰富请假参数。

        - 根据 start_date + days 自动计算 end_date
        """
        return ensure_leave_end_date(params)

    def merge_from_history(
        self,
        params: Dict[str, Any],
        history: Optional[List[dict]] = None,
    ) -> Dict[str, Any]:
        """
        从对话历史中恢复请假参数。

        遍历历史用户消息，提取已说过的请假信息。
        """
        merged = dict(params)
        if not history:
            return merged

        for msg in reversed(history):
            if msg.get("role") != "user":
                continue
            content = (msg.get("content") or "").strip()
            if not content:
                continue

            # 解析本轮内容
            parsed = parse_leave_params(content)

            # 合并缺失字段
            for key in ["leave_type", "days", "start_date", "end_date"]:
                if parsed.get(key) is not None and merged.get(key) is None:
                    merged[key] = parsed[key]

            # 如果已有类型和天数，跳出
            if merged.get("leave_type") and merged.get("days"):
                break

        return ensure_leave_end_date(merged)

    def merge_slot_from_reply(
        self,
        current: Dict[str, Any],
        query: str,
        history: Optional[List[dict]] = None,
    ) -> Dict[str, Any]:
        """
        将本轮回复合并进已有参数。

        【使用场景】
        多轮对话中，用户补充请假信息时调用。

        Args:
            current: 当前已有参数
            query: 用户本轮输入
            history: 对话历史

        Returns:
            Dict[str, Any]: 合并后的参数
        """
        merged = dict(current)
        merged.update(parse_leave_params(query))
        merged = self.merge_from_history(merged, history)
        merged = self.normalize_params(merged)
        merged = self.enrich_params(merged)
        return merged

    # ---- 便捷方法 ----

    def is_leave_submit_request(self, query: str) -> bool:
        """判断是否为请假提交请求。"""
        return is_leave_submit_request(query)

    def parse_date(self, query: str) -> Optional[str]:
        """解析请假开始日期。"""
        return _parse_start_date(query)

    def compute_end_date(self, start_date: str, days: int) -> Optional[str]:
        """计算请假结束日期。"""
        try:
            start_dt = datetime.strptime(str(start_date), "%Y-%m-%d")
            end_dt = start_dt + timedelta(days=int(days) - 1)
            return end_dt.strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            logger.debug("compute_end_date 失败: start_date=%r days=%r", start_date, days)
            return None

    def __repr__(self) -> str:
        return f"<LeaveHandler required={self.required_slots}>"


# ---- 兼容别名（供旧代码导入）----

def submit_leave_missing_fields(params: Dict[str, Any]) -> List[str]:
    """
    请假缺失字段计算（旧 API 兼容）。

    使用 Handler 模式时请直接使用 LeaveHandler.missing_fields()。
    """
    handler = LeaveHandler()
    return handler.missing_fields(params)


def parse_leave_submit_params(query: str) -> Dict[str, Any]:
    """
    解析请假参数（旧 API 兼容）。

    使用 Handler 模式时请直接使用 LeaveHandler.parse_params()。
    """
    handler = LeaveHandler()
    return handler.parse_params(query)


# 导出辅助函数供外部使用
__all__ = [
    "LeaveHandler",
    "is_leave_submit_request",
    "is_leave_date_fragment",
    "merge_leave_query_parts",
    "ensure_leave_end_date",
    "parse_leave_params",
    "submit_leave_missing_fields",
    "parse_leave_submit_params",
    "LEAVE_SUBMIT_PATTERNS",
    "DATE_FRAGMENT",
    "LEAVE_TYPE_ALIASES",
]
