# -*- coding: utf-8 -*-
"""
Guardrails 统一入口（ind-11 Phase C）。

| 模块 | 职责 |
|------|------|
| input_guard | 入站 query 校验 |
| tool_guard | 工具路由 / 写操作执行闸门 |
| output_guard | 出站回答裁剪与校验 |

兼容：`services/query_guard.py`、`services/intent/tool_route_guard.py` 仍可用。
"""
from .input_guard import QueryValidationError, validate_query
from .output_guard import (
    FALLBACK_OUTPUT_MESSAGE,
    finalize_output,
    guard_stream_delta,
    sanitize_output,
    validate_output,
)
from .tool_guard import (
    block_route_to_clarify,
    check_tool_execution_allowed,
    validate_tool_invoke,
)

__all__ = [
    "QueryValidationError",
    "validate_query",
    "FALLBACK_OUTPUT_MESSAGE",
    "sanitize_output",
    "validate_output",
    "guard_stream_delta",
    "finalize_output",
    "block_route_to_clarify",
    "check_tool_execution_allowed",
    "validate_tool_invoke",
]
