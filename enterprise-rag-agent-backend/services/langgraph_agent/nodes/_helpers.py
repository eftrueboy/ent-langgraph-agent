# -*- coding: utf-8 -*-
"""节点辅助：澄清、填槽、工具参数、DM 收尾。"""
import logging
from typing import Dict, Any, List
from datetime import datetime, timedelta

from tools.sqlite_tool import query_employee_info
from services.dialogue_manager import dm_on_tool_success
from services.intent.exceptions import IntentParseError
from services.slot_schema import (
    canonical_name_missing,
    get_person_name,
    has_person_name,
    is_name_field,
    normalize_params_for_tool,
)

logger = logging.getLogger(__name__)

def get_employee_names() -> List[str]:
    """获取所有员工姓名。"""
    employees = query_employee_info()
    try:
        return [e["name"] for e in employees if isinstance(e, dict) and e.get("name")]
    except (KeyError, TypeError, ValueError) as exc:
        logger.warning(
            "employee_name_parse_failed",
            extra={"error_type": type(exc).__name__, "error": str(exc)},
        )
        raise IntentParseError("员工信息解析失败", detail=str(exc)[:200]) from exc


def try_fill_missing(intent: str, params: Dict, missing_fields: List[str]) -> tuple:
    """智能推断缺失参数"""
    corrected = params.copy()
    still_missing = []

    for field in missing_fields:
        if field == "start_date":
            corrected["start_date"] = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
            from services.intent.handlers.leave_handler import ensure_leave_end_date

            corrected = ensure_leave_end_date(corrected)
        elif field == "end_date":
            days = corrected.get("days", 1)
            corrected["end_date"] = (datetime.now() + timedelta(days=days)).strftime("%Y-%m-%d")
        elif field == "days":
            # 天数不能默认填充，必须追问用户
            still_missing.append(field)
        elif field == "leave_type":
            still_missing.append(field)
        elif is_name_field(field):
            still_missing.append(canonical_name_missing(intent))
        else:
            still_missing.append(field)

    return corrected, still_missing


def _format_direct_tool_answer(formatted: str) -> str:
    """MULTI_TOOL 直出：保留工具层完整字段，不经过 Executor 裁剪。"""
    body = (formatted or "").strip() or "未查询到相关业务数据。"
    if "答案来源" not in body:
        body = f"{body}\n\n答案来源：业务数据"
    return body


def _finalize_tool_result(session_id: str, result: Dict[str, Any]) -> Dict[str, Any]:
    """工具成功且无后续 DAG 任务时清除 DM pending（ind-6 G1）。"""
    tool_result = result.get("tool_result") or {}
    if tool_result.get("status") == "success" and not result.get("keep_pending"):
        dm_on_tool_success(session_id, has_next_task=bool(result.get("has_next_task")))
    return result


def _prepare_tool_call_args(
    tool_name: str,
    task_params: Dict[str, Any],
    shared_params: Dict[str, Any],
    execution_variables: Dict[str, Any],
) -> Dict[str, Any]:
    """
    合并共享参数、变量绑定结果，并补齐请假类工具所需字段。
    """
    from services.variable_binding import bind_variables

    merged = dict(shared_params or {})
    merged.update(bind_variables(task_params or {}, execution_variables or {}))
    merged = normalize_params_for_tool(tool_name, merged)

    if tool_name == "submit_leave_approval":
        days_val = merged.pop("days", None)
        if days_val is not None and "start_date" not in merged:
            try:
                n_days = int(days_val)
            except (TypeError, ValueError):
                n_days = 1
            if n_days <= 0:
                merged["days"] = 0
            else:
                start = datetime.now() + timedelta(days=1)
                merged.setdefault("start_date", start.strftime("%Y-%m-%d"))
                merged.setdefault(
                    "end_date",
                    (start + timedelta(days=n_days - 1)).strftime("%Y-%m-%d"),
                )
        from services.intent.handlers.leave_handler import ensure_leave_end_date

        merged = ensure_leave_end_date(merged)
        merged = normalize_params_for_tool(tool_name, merged)

    merged.pop("_anchor_query", None)
    return merged
