# -*- coding: utf-8 -*-
"""
工具处理器包（Handler 模式）。

【模块结构】
- base_handler.py: 基类定义 + 工具函数
- registry.py: 注册器（工厂模式）
- leave_handler.py: 请假处理器
- reimburse_handler.py: 报销处理器

【使用方式】
```python
from services.intent.handlers import get_handler, HANDLER_REGISTRY

# 获取单个处理器
handler = get_handler("submit_leave_approval")

# 获取所有写操作处理器
for handler in HANDLER_REGISTRY.write_handlers:
    print(handler.tool_name)

# 使用工具函数
from services.intent.handlers import compute_missing_fields, clarification_question
```
"""
from __future__ import annotations

from .base_handler import (
    BaseToolHandler,
    WRITE_TOOLS,
    TOOL_SUBMIT_LEAVE,
    TOOL_SUBMIT_REIMBURSE,
    COMPOSITE_ROUTE_INTENTS,
    # 工具函数
    is_write_tool,
    is_pending_write_tool,
    is_slot_fill_continuation,
    is_slot_fill_continuation_route,
    compute_missing_fields,
    merge_slot_from_reply,
    clarification_question,
    attach_anchor,
    preserve_anchor,
    enter_slot_collection,
    enter_leave_clarify,
    enter_clarify_generic,
    build_guard_route,
    should_bypass_write_guard,
    is_ready,
    recover_write_tool_anchor,
    is_write_tool_ready,
    resolve_guard_context,
)
from .registry import (
    HandlerRegistry,
    HANDLER_REGISTRY,
    get_handler,
    get_write_handlers,
    register_handler,
    parse_params,
    compute_missing,
    ask_clarification,
)

__all__ = [
    # 基类
    "BaseToolHandler",
    "WRITE_TOOLS",
    "TOOL_SUBMIT_LEAVE",
    "TOOL_SUBMIT_REIMBURSE",
    "COMPOSITE_ROUTE_INTENTS",
    # 工具函数
    "is_write_tool",
    "is_pending_write_tool",
    "is_slot_fill_continuation",
    "is_slot_fill_continuation_route",
    "compute_missing_fields",
    "merge_slot_from_reply",
    "clarification_question",
    "attach_anchor",
    "preserve_anchor",
    "enter_slot_collection",
    "enter_leave_clarify",
    "enter_clarify_generic",
    "build_guard_route",
    "should_bypass_write_guard",
    "is_ready",
    "recover_write_tool_anchor",
    "is_write_tool_ready",
    "resolve_guard_context",
    # 注册器
    "HandlerRegistry",
    "HANDLER_REGISTRY",
    "get_handler",
    "get_write_handlers",
    "register_handler",
    "parse_params",
    "compute_missing",
    "ask_clarification",
]
