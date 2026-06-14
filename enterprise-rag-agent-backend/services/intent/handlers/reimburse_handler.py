# -*- coding: utf-8 -*-
"""
报销提交处理器。

【职责】
- 解析报销参数（费用类型、金额、说明）
- 计算缺失字段
- 生成追问话术
- 锚点句管理

【与旧代码的关系】
- 整合 reimburse_params.py 中的解析逻辑
- 整合 write_action_flow.py 中的报销相关函数
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

from config import Config

from .base_handler import BaseToolHandler, TOOL_SUBMIT_REIMBURSE
from services.slot_schema import (
    _load_known_names,
    canonical_name_missing,
    get_person_name,
    has_person_name,
    is_likely_person_name,
    missing_includes_name,
)


# ---------------------------------------------------------------------------
# 模式定义
# ---------------------------------------------------------------------------

# 有效费用类型枚举（业务层规范）
EXPENSE_TYPE_VALUES: frozenset[str] = frozenset({
    "差旅费",
    "交通费",
    "餐费",
    "办公用品",
    "其他",
})

# 别名 → 标准名（仅覆盖非标准表述）
EXPENSE_TYPE_ALIASES: Dict[str, str] = {
    "差旅": "差旅费",
    "差旅费": "差旅费",
    "交通": "交通费",
    "交通费": "交通费",
    "打车": "交通费",
    "餐费": "餐费",
    "餐饮": "餐费",
    "办公": "办公用品",
    "办公用品": "办公用品",
    "其他费用": "其他",
}


def normalize_expense_type(raw: str) -> Optional[str]:
    """
    将用户输入归一化为标准费用类型。

    优先别名匹配 → 包含匹配 → 无效返回 None。
    """
    q = (raw or "").strip()
    if not q:
        return None

    # 别名映射（精确匹配）
    if q in EXPENSE_TYPE_ALIASES:
        return EXPENSE_TYPE_ALIASES[q]

    # 【修复】枚举匹配：使用包含匹配，而非整个字符串匹配
    # 支持 "我想报销差旅费 2500 元" 这种完整句子
    for expense_type in EXPENSE_TYPE_VALUES:
        if expense_type in q or expense_type[:2] in q:
            return expense_type

    # 【新增】费用关键词兜底匹配
    # 处理 "报销差旅" 这种省略了"费"的情况
    if "差旅" in q:
        return "差旅费"
    if "交通" in q:
        return "交通费"
    if "餐饮" in q or "餐费" in q:
        return "餐费"
    if "办公" in q:
        return "办公用品"

    return None

AMOUNT_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:元|块|人民币|rmb)?",
    re.IGNORECASE,
)
# 多轮合并历史时须带货币单位，避免「2天」「3天年假」被误当成金额
AMOUNT_STRICT_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:元|块|人民币|rmb)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# ReimburseHandler 实现
# ---------------------------------------------------------------------------

_REIMBURSE_NAME_PATTERNS = [
    # "帮张三报销" / "代孙七报销"
    re.compile(r"(?:帮|代)(?:我)?([\u4e00-\u9fa5]{2,4})(?:报)销"),
    # "张三的差旅费报销" / "孙七报销差旅费"
    re.compile(r"([\u4e00-\u9fa5]{2,4})(?:的)?(?:差旅费|交通费|餐费|办公用品)报销"),
    # "提交张三的差旅费报销"
    re.compile(r"提交(?:[\u4e00-\u9fa5]{2,4}的)?(?:差旅费|交通费|餐费|办公用品)报销"),
]


def _extract_reimburse_name(query: str) -> Optional[str]:
    """ReimburseHandler 专属姓名提取（优先级：NER > 已知员工库 > 正则）。"""
    # L1: NER 优先（结果经过 is_likely_person_name 三重校验）
    if Config.GLINER_ENABLED:
        from services.intent.nlu.entities import extract_person

        ner_name = extract_person(query)
        if ner_name and is_likely_person_name(ner_name):
            return ner_name

    # L2: 已知员工库匹配
    known = _load_known_names(None)
    for name in sorted(known, key=len, reverse=True):
        if name in query:
            return name
    for pat in _REIMBURSE_NAME_PATTERNS:
        m = pat.search(query)
        if m:
            return m.group(1)
    return None


def parse_reimburse_params(query: str) -> Dict[str, Any]:
    """从用户表述中解析报销槽位。"""
    params: Dict[str, Any] = {}
    q = (query or "").strip()
    if not q:
        return params

    # 费用类型：别名匹配 + 枚举兜底
    expense = normalize_expense_type(q)
    if expense:
        params["expense_type"] = expense

    m = AMOUNT_STRICT_PATTERN.search(q) or AMOUNT_PATTERN.search(q)
    if m:
        try:
            params["amount"] = float(m.group(1))
        except ValueError:
            logger.debug("金额解析失败: query=%r", query[:80])

    desc_m = re.search(r"(?:说明|备注|事由)[:：]?\s*(.+)$", q)
    if desc_m:
        params["description"] = desc_m.group(1).strip()[:200]

    return params


def merge_reimburse_params_from_history(
    params: Dict[str, Any],
    history: Optional[List[dict]] = None,
) -> Dict[str, Any]:
    """从近期用户轮次恢复已说过的报销槽位。"""
    merged = dict(params or {})
    if not history:
        return merged
    for msg in reversed(history):
        if msg.get("role") != "user":
            continue
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        parsed = parse_reimburse_params(content)
        for key in ("expense_type", "description"):
            if parsed.get(key) is not None and merged.get(key) is None:
                merged[key] = parsed[key]
        if merged.get("amount") is None:
            m = AMOUNT_STRICT_PATTERN.search(content)
            if m:
                try:
                    merged["amount"] = float(m.group(1))
                except ValueError:
                    logger.debug("金额合并失败: part=%r", part[:80])
        if merged.get("expense_type") is not None and merged.get("amount") is not None:
            break
    return merged


def compute_reimburse_missing(params: Dict[str, Any]) -> List[str]:
    """报销提交缺槽；姓名优先单独追问。"""
    if not isinstance(params, dict):
        return [canonical_name_missing("submit_reimbursement")]
    if not has_person_name(params):
        return [canonical_name_missing("submit_reimbursement")]
    missing: List[str] = []
    if not params.get("expense_type"):
        missing.append("expense_type")
    if params.get("amount") is None:
        missing.append("amount")
    return missing


# ---------------------------------------------------------------------------
# ReimburseHandler 实现
# ---------------------------------------------------------------------------

class ReimburseHandler(BaseToolHandler):
    """
    报销提交处理器。

    【槽位定义】
    - required_slots: 必填槽位（姓名、费用类型、金额）
    - optional_slots: 选填槽位（说明）

    【状态流转】
    1. 解析参数 → parse_params()
    2. 计算缺失 → missing_fields()
    3. 生成追问 → clarification_question()
    4. 验证参数 → validate()
    """

    tool_name: str = TOOL_SUBMIT_REIMBURSE
    required_slots: List[str] = [
        "employee_name",
        "expense_type",
        "amount",
    ]
    optional_slots: List[str] = [
        "description",
    ]

    # 追问话术模板
    CLARIFICATION_TEMPLATES = {
        "employee_name": "请问您是谁？请告诉我您的姓名（例如：我是张三）。",
        "expense_type": "请问本次报销的费用类型是什么？（差旅费/交通费/餐费/办公用品/其他）",
        "amount": "请问报销金额是多少？（例如：500元）",
    }

    def parse_params(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        从用户输入解析报销参数。

        Args:
            query: 用户当前输入
            context: 额外上下文

        Returns:
            Dict[str, Any]: 解析后的参数
        """
        params = parse_reimburse_params(query)

        # 姓名提取（Handler 专属逻辑）
        name = _extract_reimburse_name(query)
        if name:
            params["employee_name"] = name

        # 从上下文合并已有参数（只取正式槽位，过滤内部辅助字段）
        if context:
            existing = context.get("params") or {}
            for key in self.required_slots + self.optional_slots:
                if key not in params and key in existing:
                    params[key] = existing[key]

        # 当本轮有新的正式姓名时，删除陈旧的锚点干扰字段
        if params.get("employee_name") and params.get("employee_name") != "我想报销":
            params.pop("_anchor_query", None)

        return params

    def extract_name_from_query(self, query: str) -> Optional[str]:
        """ReimburseHandler 专属姓名提取。"""
        return _extract_reimburse_name(query)

    def missing_fields(self, params: Dict[str, Any]) -> List[str]:
        """
        计算报销缺失的必填槽位。

        【优先级】
        1. 姓名单独追问
        2. 费用类型
        3. 金额
        """
        return compute_reimburse_missing(params)

    def clarification_question(self, missing: List[str]) -> str:
        """
        根据缺失槽位生成追问话术。

        Args:
            missing: 缺失的槽位列表

        Returns:
            str: 追问话术
        """
        if not missing:
            return "请告诉我您的报销信息。"

        # 按优先级追问第一个缺失槽位
        for slot in ["employee_name", "expense_type", "amount"]:
            if slot in missing:
                return self.CLARIFICATION_TEMPLATES.get(
                    slot,
                    f"请补充{slot}信息。"
                )

        return "请告诉我您的报销信息。"

    def validate(self, params: Dict[str, Any]) -> bool:
        """
        验证报销参数是否完整有效。

        Args:
            params: 槽位字典

        Returns:
            bool: 是否有效
        """
        # 必须有姓名
        if not has_person_name(params):
            return False

        # 必须有费用类型
        if not params.get("expense_type"):
            return False

        # 必须有金额
        amount = params.get("amount")
        if amount is None or not isinstance(amount, (int, float)) or amount <= 0:
            return False

        return True

    def normalize_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        规范化报销参数。

        - 确保 expense_type 为标准值
        - 确保 amount 为浮点数
        """
        out = dict(params)

        # 规范化费用类型（统一用 normalize_expense_type 处理别名和枚举）
        expense_type = out.get("expense_type")
        if expense_type:
            normalized = normalize_expense_type(str(expense_type))
            if normalized:
                out["expense_type"] = normalized

        # 规范化金额
        amount = out.get("amount")
        if amount is not None:
            try:
                out["amount"] = float(amount)
            except (ValueError, TypeError):
                logger.debug("amount 规范化失败: amount=%r", amount)

        return out

    def enrich_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        丰富报销参数。

        目前无额外推导逻辑，保留扩展性。
        """
        return dict(params)

    def merge_from_history(
        self,
        params: Dict[str, Any],
        history: Optional[List[dict]] = None,
    ) -> Dict[str, Any]:
        """
        从对话历史中恢复报销参数。

        遍历历史用户消息，提取已说过的报销信息。
        """
        return merge_reimburse_params_from_history(params, history)

    def merge_slot_from_reply(
        self,
        current: Dict[str, Any],
        query: str,
        history: Optional[List[dict]] = None,
    ) -> Dict[str, Any]:
        """
        将本轮回复合并进已有参数。

        【使用场景】
        多轮对话中，用户补充报销信息时调用。

        Args:
            current: 当前已有参数
            query: 用户本轮输入
            history: 对话历史

        Returns:
            Dict[str, Any]: 合并后的参数
        """
        merged = dict(current)
        merged.update(parse_reimburse_params(query))
        merged = self.merge_from_history(merged, history)
        merged = self.normalize_params(merged)
        merged = self.enrich_params(merged)
        return merged

    # ---- 便捷方法 ----

    def parse_amount(self, query: str) -> Optional[float]:
        """从查询中解析报销金额。"""
        m = AMOUNT_STRICT_PATTERN.search(query) or AMOUNT_PATTERN.search(query)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                logger.debug("金额提取失败: query=%r", query[:80])
        return None

    def parse_expense_type(self, query: str) -> Optional[str]:
        """从查询中解析费用类型（别名匹配 + 枚举精确匹配）。"""
        q = (query or "").strip()
        if not q:
            return None
        # 先尝试完整匹配
        result = normalize_expense_type(q)
        if result:
            return result
        # 再尝试子串匹配（兼容"餐饮费"、"差旅费用"等含别名/枚举词的长表述）
        for key, canonical in EXPENSE_TYPE_ALIASES.items():
            if key in q:
                return canonical
        for val in EXPENSE_TYPE_VALUES:
            if val in q:
                return val
        return None

    def __repr__(self) -> str:
        return f"<ReimburseHandler required={self.required_slots}>"


# ---- 兼容别名（供旧代码导入）----

def reimburse_missing_fields(params: Dict[str, Any]) -> List[str]:
    """
    报销缺失字段计算（旧 API 兼容）。

    使用 Handler 模式时请直接使用 ReimburseHandler.missing_fields()。
    """
    handler = ReimburseHandler()
    return handler.missing_fields(params)
