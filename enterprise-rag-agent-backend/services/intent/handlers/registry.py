# -*- coding: utf-8 -*-
"""
工具处理器注册表（意图工厂模式）。

【设计目标】
- 新增工具只需创建 Handler 并注册到本模块
- 通过 get_handler() 获取处理器，遵循依赖倒置原则
- 支持按工具名查询

【使用方式】
```python
from services.intent.handlers.registry import HANDLER_REGISTRY

# 获取处理器
handler = HANDLER_REGISTRY.get("submit_leave_approval")

# 遍历所有写操作处理器
for handler in HANDLER_REGISTRY.write_handlers:
    print(handler.tool_name)
```
"""
from __future__ import annotations

from typing import Dict, List, Optional, Type, TYPE_CHECKING

from .base_handler import BaseToolHandler, WRITE_TOOLS

if TYPE_CHECKING:
    from .leave_handler import LeaveHandler
    from .reimburse_handler import ReimburseHandler


class HandlerRegistry:
    """
    工具处理器注册表。

    支持按工具名注册和获取处理器。
    """

    def __init__(self):
        self._handlers: Dict[str, BaseToolHandler] = {}
        self._initialized: bool = False

    def register(self, handler: BaseToolHandler) -> None:
        """
        注册一个处理器。

        Args:
            handler: 工具处理器实例

        Raises:
            ValueError: 如果 tool_name 为空或已注册
        """
        if not handler.tool_name:
            raise ValueError("Handler must have a non-empty tool_name")
        if handler.tool_name in self._handlers:
            raise ValueError(f"Handler for '{handler.tool_name}' already registered")
        self._handlers[handler.tool_name] = handler

    def get(self, tool_name: str) -> Optional[BaseToolHandler]:
        """
        获取工具处理器。

        Args:
            tool_name: 工具名称

        Returns:
            BaseToolHandler 或 None
        """
        return self._handlers.get(tool_name)

    def get_or_raise(self, tool_name: str) -> BaseToolHandler:
        """
        获取工具处理器，不存在则抛出异常。

        Args:
            tool_name: 工具名称

        Returns:
            BaseToolHandler

        Raises:
            KeyError: 如果处理器不存在
        """
        handler = self.get(tool_name)
        if handler is None:
            raise KeyError(f"No handler registered for tool '{tool_name}'")
        return handler

    def unregister(self, tool_name: str) -> bool:
        """
        注销处理器。

        Args:
            tool_name: 工具名称

        Returns:
            bool: 是否成功注销
        """
        return self._handlers.pop(tool_name, None) is not None

    def is_registered(self, tool_name: str) -> bool:
        """
        检查处理器是否已注册。

        Args:
            tool_name: 工具名称

        Returns:
            bool
        """
        return tool_name in self._handlers

    @property
    def handlers(self) -> Dict[str, BaseToolHandler]:
        """获取所有已注册的处理器。"""
        return dict(self._handlers)

    @property
    def write_handlers(self) -> List[BaseToolHandler]:
        """获取所有写操作处理器。"""
        return [h for h in self._handlers.values() if h.is_write_tool()]

    @property
    def tool_names(self) -> List[str]:
        """获取所有已注册的工具名称。"""
        return list(self._handlers.keys())

    @property
    def write_tool_names(self) -> List[str]:
        """获取所有写操作工具名称。"""
        return [h.tool_name for h in self.write_handlers]

    def clear(self) -> None:
        """清空所有注册。"""
        self._handlers.clear()
        self._initialized = False

    def _init_handlers(self) -> None:
        """初始化所有内置处理器。"""
        if self._initialized:
            return

        from .leave_handler import LeaveHandler
        from .reimburse_handler import ReimburseHandler
        from .read_handler import (
            ApprovalStatusHandler,
            AttendanceHandler,
            SalaryHandler,
            EmployeeInfoHandler,
            LeaveBalanceHandler,
        )

        # 写工具 Handler
        self.register(LeaveHandler())
        self.register(ReimburseHandler())

        # 读工具 Handler
        self.register(ApprovalStatusHandler())
        self.register(AttendanceHandler())
        self.register(SalaryHandler())
        self.register(EmployeeInfoHandler())
        self.register(LeaveBalanceHandler())

        self._initialized = True

    def __repr__(self) -> str:
        return f"<HandlerRegistry tools={self.tool_names}>"


# ---------------------------------------------------------------------------
# 全局注册表实例
# ---------------------------------------------------------------------------

HANDLER_REGISTRY = HandlerRegistry()


def get_handler(tool_name: str) -> Optional[BaseToolHandler]:
    """
    获取工具处理器（快捷函数）。

    Args:
        tool_name: 工具名称

    Returns:
        BaseToolHandler 或 None
    """
    HANDLER_REGISTRY._init_handlers()
    return HANDLER_REGISTRY.get(tool_name)


def get_write_handlers() -> List[BaseToolHandler]:
    """
    获取所有写操作处理器（快捷函数）。

    Returns:
        List[BaseToolHandler]
    """
    HANDLER_REGISTRY._init_handlers()
    return HANDLER_REGISTRY.write_handlers


def register_handler(handler: BaseToolHandler) -> None:
    """
    注册工具处理器（快捷函数）。

    Args:
        handler: 工具处理器实例
    """
    HANDLER_REGISTRY._init_handlers()
    HANDLER_REGISTRY.register(handler)


def is_write_tool(tool_name: str) -> bool:
    """
    判断是否为写操作工具。

    Args:
        tool_name: 工具名称

    Returns:
        bool
    """
    return tool_name in WRITE_TOOLS


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------

def parse_params(tool_name: str, query: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    解析工具参数（快捷函数）。

    Args:
        tool_name: 工具名称
        query: 用户输入
        context: 额外上下文

    Returns:
        Dict[str, Any]: 解析后的参数
    """
    handler = get_handler(tool_name)
    if handler:
        return handler.parse_params(query, context)
    return {}


def compute_missing(tool_name: str, params: Dict[str, Any]) -> List[str]:
    """
    计算缺失槽位（快捷函数）。

    Args:
        tool_name: 工具名称
        params: 当前参数

    Returns:
        List[str]: 缺失槽位列表
    """
    handler = get_handler(tool_name)
    if handler:
        return handler.missing_fields(params)
    return []


def ask_clarification(tool_name: str, missing: List[str]) -> str:
    """
    生成追问话术（快捷函数）。

    Args:
        tool_name: 工具名称
        missing: 缺失槽位列表

    Returns:
        str: 追问话术
    """
    handler = get_handler(tool_name)
    if handler:
        return handler.clarification_question(missing)
    return "请补充更多信息。"
