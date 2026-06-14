"""
工具调用参数校验与规范化。
"""
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from tools.tool_schema import LEAVE_TYPES, TOOL_SCHEMAS, list_tool_names

DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _parse_date(value: str) -> Optional[str]:
    if not value or not DATE_PATTERN.match(str(value).strip()):
        return None
    try:
        datetime.strptime(value.strip(), "%Y-%m-%d")
        return value.strip()
    except ValueError:
        return None


def _validate_employee_name(name: str) -> Tuple[bool, str]:
    from tools.tool_router import get_employee_names

    name = (name or "").strip()
    if not name:
        return False, "员工姓名不能为空"
    known = get_employee_names()
    if known and name not in known:
        return False, f"未找到员工「{name}」，已知员工：{', '.join(known)}"
    return True, name


def _check_any_of(args: Dict[str, Any], any_of: List[Dict]) -> Optional[str]:
    for clause in any_of:
        required = clause.get("required", [])
        if all(args.get(field) not in (None, "") for field in required):
            return None
    fields = ", ".join(
        "/".join(c.get("required", [])) for c in any_of
    )
    return f"至少需要提供以下参数之一：{fields}"


def validate_and_normalize_tool_call(
    tool_call: Dict[str, Any],
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """
    校验并规范化工具调用。
    :return: (是否通过, 错误信息或空, 规范化后的 tool_call)
    """
    if not tool_call or not isinstance(tool_call, dict):
        return False, "工具调用格式无效", None

    tool_name = (tool_call.get("tool") or "").strip()
    if tool_name not in TOOL_SCHEMAS:
        return False, f"未知工具: {tool_name}，可用: {', '.join(list_tool_names())}", None

    raw_args = tool_call.get("args") or {}
    if not isinstance(raw_args, dict):
        return False, "args 必须是对象", None

    from services.slot_schema import normalize_params_for_tool

    raw_args = normalize_params_for_tool(tool_name, raw_args)

    if tool_name == "submit_leave_approval":
        from services.intent.handlers.leave_handler import ensure_leave_end_date

        raw_args = ensure_leave_end_date(raw_args)

    schema = TOOL_SCHEMAS[tool_name]
    params = schema["parameters"]
    properties = params.get("properties", {})
    normalized: Dict[str, Any] = {}

    for key, value in raw_args.items():
        if key not in properties:
            continue
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        normalized[key] = value.strip() if isinstance(value, str) else value

    # 必填 / anyOf
    required = params.get("required", [])
    for field in required:
        if field not in normalized:
            return False, f"缺少必填参数: {field}", None

    any_of = params.get("anyOf", [])
    if any_of:
        err = _check_any_of(normalized, any_of)
        if err:
            return False, err, None

    # 类型与业务规则
    if tool_name == "query_employee_info":
        if "employee_id" in normalized:
            try:
                normalized["employee_id"] = int(normalized["employee_id"])
            except (TypeError, ValueError):
                return False, "employee_id 必须是整数", None
        if "name" in normalized:
            ok, msg = _validate_employee_name(normalized["name"])
            if not ok:
                return False, msg, None
            normalized["name"] = msg

    elif tool_name == "query_attendance":
        if "name" in normalized:
            ok, msg = _validate_employee_name(normalized["name"])
            if not ok:
                return False, msg, None
            normalized["name"] = msg
        if "date" in normalized:
            d = _parse_date(str(normalized["date"]))
            if not d:
                return False, "date 格式须为 YYYY-MM-DD", None
            normalized["date"] = d
        if "status" in normalized:
            status = str(normalized["status"]).strip().lower()
            allowed = {"normal", "late", "absent", "leave"}
            if status not in allowed:
                return False, f"status 须为: {', '.join(sorted(allowed))}", None
            normalized["status"] = status

    elif tool_name == "query_salary":
        ok, msg = _validate_employee_name(normalized.get("name", ""))
        if not ok:
            return False, msg, None
        normalized["name"] = msg

    elif tool_name == "submit_leave_approval":
        ok, msg = _validate_employee_name(normalized.get("employee_name", ""))
        if not ok:
            return False, msg, None
        normalized["employee_name"] = msg
        leave_type = normalized.get("leave_type", "").strip()
        if leave_type not in LEAVE_TYPES:
            return False, f"leave_type 须为: {', '.join(LEAVE_TYPES)}", None
        start = _parse_date(str(normalized.get("start_date", "")))
        end = _parse_date(str(normalized.get("end_date", "")))
        if not start or not end:
            return False, "start_date / end_date 须为 YYYY-MM-DD", None
        if start > end:
            return False, "开始日期不能晚于结束日期", None
        normalized["start_date"] = start
        normalized["end_date"] = end

    elif tool_name == "get_approval_status":
        if "approval_id" in normalized:
            try:
                normalized["approval_id"] = int(normalized["approval_id"])
            except (TypeError, ValueError):
                return False, "approval_id 必须是整数", None
        if "employee_name" in normalized:
            ok, msg = _validate_employee_name(normalized["employee_name"])
            if not ok:
                return False, msg, None
            normalized["employee_name"] = msg

    # 枚举校验
    for key, spec in properties.items():
        if key not in normalized:
            continue
        enum_vals = spec.get("enum")
        if enum_vals and normalized[key] not in enum_vals:
            return False, f"{key} 须为: {', '.join(enum_vals)}", None

    return True, "", {"tool": tool_name, "args": normalized}
