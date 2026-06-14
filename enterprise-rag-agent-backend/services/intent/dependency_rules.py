# -*- coding: utf-8 -*-
"""
任务依赖规则配置（P2a）。

将 `dependency.py` 中的硬编码依赖改为规则驱动，方便扩展。

【规则结构】
每条规则是一个 dict，包含：
  - name: 规则名称（唯一标识）
  - condition: callable(List[SubTask], str) → bool，是否触发
  - source_match: 从哪些 SubTask 中找"源任务"
  - target_match: 从哪些 SubTask 中找"目标任务"
  - depends_on_field: 用 task_id 还是其他字段作为依赖引用
  - params_fn: 可选 callable(SubTask, SubTask) → dict，合并 params
  - priority: int，优先级（数字小优先）；相同 priority 先定义的先执行

【使用方式】
1. 新增依赖规则 → 在 DEPENDENCY_RULES 中追加 dict
2. 修改已有规则 → 直接改对应的 dict
3. 禁用某规则 → 注释掉或设置 enabled=False
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional

from services.intent.models import SubTask


# ---------------------------------------------------------------------------
# 通用辅助
# ---------------------------------------------------------------------------

def _tool_name_in(st: SubTask, names: List[str]) -> bool:
    return st.tool_name in names


def _route_equals(st: SubTask, route: str) -> bool:
    return st.route == route


def _any_match(sts: List[SubTask], predicate: Callable[[SubTask], bool]) -> bool:
    return any(predicate(st) for st in sts)


def _find_first(sts: List[SubTask], predicate: Callable[[SubTask], bool]) -> Optional[SubTask]:
    for st in sts:
        if predicate(st):
            return st
    return None


def _get_person_name(st: SubTask) -> Optional[str]:
    from services.slot_schema import get_person_name
    return get_person_name(st.params)


# ---------------------------------------------------------------------------
# 依赖规则
# ---------------------------------------------------------------------------

def _condition_leave_balance_and_submit(sts: List[SubTask], full_query: str) -> bool:
    """年假余额查询 + 请假提交。"""
    has_balance = _any_match(sts, lambda st: st.tool_name == "query_leave_balance")
    has_submit = _any_match(sts, lambda st: st.tool_name == "submit_leave_approval")
    return has_balance and has_submit


def _condition_rag_and_reimburse(sts: List[SubTask], full_query: str) -> bool:
    """制度检索 + 报销提交。"""
    has_rag = _any_match(sts, lambda st: st.route == "rag")
    has_reimburse = _any_match(sts, lambda st: st.tool_name == "submit_reimbursement")
    return has_rag and has_reimburse


def _params_fn_leave_submit(target: SubTask, source: SubTask) -> Dict[str, Any]:
    """年假提交：合并 parsed params + leave_type + days 来源判断。"""
    from services.intent.handlers.leave_handler import parse_leave_submit_params
    from services.slot_schema import apply_person_name, get_person_name

    params: Dict[str, Any] = dict(target.params)
    parsed = parse_leave_submit_params(target.query)
    if parsed:
        params.update(parsed)

    params.setdefault("leave_type", "年假")

    # 仅当用户明确要用"剩余/全部"年假时才绑定 $remaining_days
    q = (target.query or "").strip()
    if parsed.get("days") is None and any(p in q for p in ("剩余", "全部", "都请", "休完", "请完")):
        params["days"] = "$remaining_days"

    emp = _get_person_name(source.params) or _get_person_name(target.params)
    if emp:
        params = apply_person_name(params, emp, "submit_leave_approval")

    return params


def _params_fn_reimburse_submit(target: SubTask, source: SubTask) -> Dict[str, Any]:
    """报销提交：合并 person name。"""
    from services.slot_schema import apply_person_name, get_person_name

    params: Dict[str, Any] = dict(target.params)
    emp = _get_person_name(target.params) or _get_person_name(source.params)
    if emp:
        params = apply_person_name(params, emp, "submit_reimbursement", intent_layer=True)
    return params


DEPENDENCY_RULES: Tuple[Dict[str, Any], ...] = (
    # -----------------------------------------------------------------------
    # 已有规则（保留行为不变）
    # -----------------------------------------------------------------------
    {
        "name": "leave_balance_then_submit",
        "enabled": True,
        "priority": 10,
        "condition": _condition_leave_balance_and_submit,
        "source_match": lambda st: st.tool_name == "query_leave_balance",
        "target_match": lambda st: st.tool_name == "submit_leave_approval",
        "params_fn": _params_fn_leave_submit,
        "description": "年假余额查询 → 请假提交：target depends_on source",
    },
    {
        "name": "rag_then_reimburse_submit",
        "enabled": True,
        "priority": 20,
        "condition": _condition_rag_and_reimburse,
        "source_match": lambda st: st.route == "rag",
        "target_match": lambda st: st.tool_name == "submit_reimbursement",
        "params_fn": _params_fn_reimburse_submit,
        "description": "制度检索 → 报销提交：target depends_on source",
    },

    # -----------------------------------------------------------------------
    # 可扩展新增规则示例（注释掉，可按需启用或追加新规则）
    # -----------------------------------------------------------------------
    # {
    #     "name": "salary_then_reimburse_submit",
    #     "enabled": True,
    #     "priority": 30,
    #     "condition": lambda sts, q: (
    #         _any_match(sts, lambda st: st.tool_name == "query_salary")
    #         and _any_match(sts, lambda st: st.tool_name == "submit_reimbursement")
    #     ),
    #     "source_match": lambda st: st.tool_name == "query_salary",
    #     "target_match": lambda st: st.tool_name == "submit_reimbursement",
    #     "params_fn": _params_fn_reimburse_submit,
    #     "description": "工资查询 → 报销提交",
    # },
    # {
    #     "name": "attendance_then_leave_submit",
    #     "enabled": True,
    #     "priority": 40,
    #     "condition": lambda sts, q: (
    #         _any_match(sts, lambda st: st.tool_name == "query_attendance")
    #         and _any_match(sts, lambda st: st.tool_name == "submit_leave_approval")
    #     ),
    #     "source_match": lambda st: st.tool_name == "query_attendance",
    #     "target_match": lambda st: st.tool_name == "submit_leave_approval",
    #     "params_fn": lambda target, source: dict(target.params),
    #     "description": "考勤查询 → 请假提交",
    # },
)

from typing import Tuple
