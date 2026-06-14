# -*- coding: utf-8 -*-
"""LLM 仲裁输出 JSON Schema 校验，以及工具白名单常量。

【设计原则】
本模块是意图引擎的基础模块，不依赖任何其他内部模块。
所有共享常量（如 EXECUTABLE_TOOLS）应放在这里，避免循环导入。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

VALID_TOOLS = frozenset({
    "query_employee_info",
    "query_attendance",
    "query_salary",
    "submit_leave_approval",
    "submit_reimbursement",
    "get_approval_status",
    "query_leave_balance",
})

EXECUTABLE_TOOLS = VALID_TOOLS


def is_executable_tool(name: Optional[str]) -> bool:
    """判断是否为白名单内的可执行工具。"""
    return bool(name) and name in EXECUTABLE_TOOLS


ARBITRATION_RESPONSE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["route", "tool", "clarification", "reason"],
    "properties": {
        "route": {
            "type": "string",
            "enum": ["search", "tool", "ask_user"],
        },
        "tool": {
            "anyOf": [
                {"type": "null"},
                {"type": "string", "enum": sorted(VALID_TOOLS)},
            ],
        },
        "clarification": {
            "anyOf": [{"type": "null"}, {"type": "string", "maxLength": 500}],
        },
        "reason": {
            "type": "string",
            "minLength": 1,
            "maxLength": 300,
        },
    },
}


def validate_arbitration_payload(data: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    校验 LLM 解析后的 JSON 对象。

    Returns:
        (是否通过, 错误信息列表)
    """
    if not data:
        return False, ["empty_payload"]

    try:
        import jsonschema
        from jsonschema.exceptions import SchemaError, ValidationError

        try:
            jsonschema.validate(instance=data, schema=ARBITRATION_RESPONSE_SCHEMA)
        except (ValidationError, SchemaError) as exc:
            return False, [str(exc)[:200]]
    except ImportError:
        return _validate_fallback(data)

    return _validate_route_tool_consistency(data)


def _validate_fallback(data: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """无 jsonschema 时的最小校验。"""
    errors: List[str] = []
    route = (data.get("route") or "").lower()
    if route not in ("search", "tool", "ask_user"):
        errors.append(f"invalid route: {route!r}")
    tool = data.get("tool")
    if tool is not None and tool not in VALID_TOOLS:
        errors.append(f"invalid tool: {tool!r}")
    if not (data.get("reason") or "").strip():
        errors.append("missing reason")
    if errors:
        return False, errors
    return _validate_route_tool_consistency(data)


def _validate_route_tool_consistency(data: Dict[str, Any]) -> Tuple[bool, List[str]]:
    route = (data.get("route") or "").lower()
    tool = data.get("tool")
    errors: List[str] = []
    if route == "tool" and tool not in VALID_TOOLS:
        errors.append("route=tool requires valid tool")
    if route == "ask_user" and not (data.get("clarification") or "").strip():
        errors.append("route=ask_user requires clarification")
    if route == "search" and tool not in (None, ""):
        pass
    return (len(errors) == 0, errors)
