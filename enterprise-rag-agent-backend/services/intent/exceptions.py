# -*- coding: utf-8 -*-
"""
意图服务自定义异常定义。

【设计原则】
- 层次化：每个异常继承自 IntentServiceError
- 便于上游按类型捕获，而不是 broad `except Exception`
- 日志记录由调用方负责，异常类只负责类型语义
"""

from __future__ import annotations


class IntentServiceError(Exception):
    """意图服务基础异常（所有 Intent 相关异常的基类）。"""

    def __init__(self, message: str, detail: str | None = None):
        super().__init__(message)
        self.detail = detail


# ---------------------------------------------------------------------------
# 服务降级 / 不可用
# ---------------------------------------------------------------------------

class EmbeddingServiceError(IntentServiceError):
    """Embedding 服务不可用或调用失败。"""

    def __init__(self, message: str, detail: str | None = None, degraded_code: str | None = None):
        super().__init__(message, detail)
        self.degraded_code = degraded_code


class LLMServiceError(IntentServiceError):
    """LLM 服务不可用或调用失败。"""

    def __init__(self, message: str, detail: str | None = None, degraded_code: str | None = None):
        super().__init__(message, detail)
        self.degraded_code = degraded_code


# ---------------------------------------------------------------------------
# 解析 / 验证失败
# ---------------------------------------------------------------------------

class IntentParseError(IntentServiceError):
    """意图解析失败（格式错误、验证失败等）。"""

    pass


class SlotValidationError(IntentServiceError):
    """槽位验证失败。"""

    pass


class ConfigurationError(IntentServiceError):
    """配置错误（YAML 缺失、字段类型错误等）。"""

    pass
