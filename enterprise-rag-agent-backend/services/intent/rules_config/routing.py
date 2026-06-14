# -*- coding: utf-8 -*-
"""
路由信号 re-export（P0-3）。

实现见 ``routing_signals``；本模块保持 ``from services.intent.rules_config.routing import ...`` 路径不变。
"""
from .routing_signals import needs_search, needs_tool_call

__all__ = ["needs_search", "needs_tool_call"]
