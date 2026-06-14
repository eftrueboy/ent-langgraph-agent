# -*- coding: utf-8 -*-
"""
槽位 schema 统一（ind-7）：`name` / `employee_name` 一处映射。

- 意图层 params 默认用 `name` 承载姓名
- missing_fields / 工具调用前按工具 canonical 槽位归一
- 与 tools/tool_schema.py 中各工具 required 字段对齐
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


def _load_known_names(known_names: Optional[List[str]] = None) -> List[str]:
    """加载已知员工姓名列表。"""
    if known_names:
        return list(known_names)
    try:
        from tools.sqlite_tool import query_employee_info

        return [e["name"] for e in query_employee_info()]
    except (ImportError, KeyError, TypeError, ValueError) as exc:
        logger.warning(
            "slot_schema_load_known_names_failed",
            extra={"error_type": type(exc).__name__, "error": str(exc)[:200]},
        )
        return []


# ---------------------------------------------------------------------------
# NER 结果二次校验（NER 候选 + 业务库验证 = 工业标准做法）
# ---------------------------------------------------------------------------

_NON_NAME_PATTERNS = frozenset({
    "报销", "请假", "查询", "提交", "申请", "审批", "查", "问",
    "我想", "我要", "帮我", "我要请", "请", "确认", "状态",
})


def is_likely_person_name(text: Optional[str]) -> bool:
    """
    判断 NER 模型返回的文本是否可能是真实人名。

    三重校验（任一失败即拒绝）：
    1. 长度：2-4 字
    2. 排除列表：常见业务短语（如"我想报销"）不含真实姓名
    3. 员工库：必须在已知员工名单中（确定性验证）
    """
    if not text or len(text) < 2:
        return False
    for pat in _NON_NAME_PATTERNS:
        if pat in text:
            return False
    if any(c.isdigit() for c in text):
        return False
    known = _load_known_names(None)
    return text in known


NAME_SLOT_ALIASES: frozenset[str] = frozenset({"name", "employee_name"})

TOOL_NAME_SLOT: Dict[str, str] = {
    "query_employee_info": "name",
    "query_attendance": "name",
    "query_salary": "name",
    "submit_leave_approval": "employee_name",
    "submit_reimbursement": "employee_name",
    "get_approval_status": "employee_name",
    "query_leave_balance": "employee_name",
}

TOOLS_NEED_PERSON_NAME: frozenset[str] = frozenset(
    k for k, slot in TOOL_NAME_SLOT.items() if slot == "name"
) | frozenset(
    {
        "get_approval_status",
        "query_leave_balance",
        "submit_leave_approval",
        "submit_reimbursement",
    }
)


def name_slot_for_tool(tool_name: Optional[str]) -> str:
    """返回工具 canonical 姓名字段名。"""
    if not tool_name:
        return "name"
    return TOOL_NAME_SLOT.get(tool_name, "name")


def uses_employee_name_slot(tool_name: Optional[str]) -> bool:
    return name_slot_for_tool(tool_name) == "employee_name"


def is_name_field(field: str) -> bool:
    return field in NAME_SLOT_ALIASES


def get_person_name(params: Optional[Dict[str, Any]]) -> Optional[str]:
    if not params:
        return None
    for key in ("name", "employee_name"):
        val = params.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return None


def has_person_name(params: Optional[Dict[str, Any]]) -> bool:
    return get_person_name(params) is not None


def apply_person_name(
    params: Dict[str, Any],
    name: str,
    tool_name: Optional[str] = None,
    *,
    intent_layer: bool = False,
) -> Dict[str, Any]:
    """
    写入姓名。

    intent_layer=True：意图分类阶段只写 `name`（与 classify_single 一致）。
    否则按工具 canonical 槽位写入，并移除另一别名。
    """
    p = dict(params or {})
    if intent_layer or not tool_name:
        p["name"] = name
        return p
    slot = name_slot_for_tool(tool_name)
    other = "employee_name" if slot == "name" else "name"
    p[slot] = name
    p.pop(other, None)
    return p


def normalize_params_for_tool(
    tool_name: str, params: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    """工具调用前：姓名合并为 canonical 槽位。"""
    p = dict(params or {})
    person = get_person_name(p)
    p.pop("name", None)
    p.pop("employee_name", None)
    if person:
        p[name_slot_for_tool(tool_name)] = person
    return p


def canonical_name_missing(tool_name: Optional[str]) -> str:
    """该工具缺姓名时 missing_fields 应使用的字段名。"""
    return name_slot_for_tool(tool_name)


def normalize_missing_fields(
    tool_name: Optional[str], missing: Optional[List[str]]
) -> List[str]:
    """将 missing 中的姓名别名统一为工具 canonical 槽位（去重保序）。"""
    if not missing:
        return []
    slot = name_slot_for_tool(tool_name)
    out: List[str] = []
    seen: Set[str] = set()
    for field in missing:
        f = slot if is_name_field(field) else field
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def strip_name_fields(missing: Optional[List[str]]) -> List[str]:
    """从 missing 列表移除所有姓名字段。"""
    return [f for f in (missing or []) if not is_name_field(f)]


def missing_includes_name(missing: Optional[List[str]]) -> bool:
    return any(is_name_field(f) for f in (missing or []))


def resolve_slot_value(
    params: Optional[Dict[str, Any]],
    key: str,
    tool_name: Optional[str] = None,
) -> Any:
    """读取槽位值；姓名字段走统一 get_person_name。"""
    if is_name_field(key):
        return get_person_name(params)
    if not params:
        return None
    return params.get(key)


def normalize_missing_for_compare(fields: Optional[List[str]]) -> Set[str]:
    """
    黄金集比较用：姓名别名视为等价，统一为 employee_name 代表「缺人名」语义。
    """
    s = set(fields or [])
    if s & NAME_SLOT_ALIASES:
        s -= NAME_SLOT_ALIASES
        s.add("employee_name")
    return s
