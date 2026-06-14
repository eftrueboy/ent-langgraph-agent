# -*- coding: utf-8 -*-
"""
外部依赖韧性：超时分类、熔断、degraded 响应码。

degraded_code 写入 intent meta / trace，供 SSE metadata.intent 与日志统计。
熔断参数从 config.py 读取（支持 .env 覆盖）。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional

from config import Config


class DegradedCode(str, Enum):
    """依赖降级原因（ok 表示未降级）。"""

    OK = "ok"
    TIMEOUT = "timeout"
    CIRCUIT_OPEN = "circuit_open"
    HTTP_ERROR = "http_error"
    SCHEMA_INVALID = "schema_invalid"
    SERVICE_UNAVAILABLE = "service_unavailable"
    PARSE_ERROR = "parse_error"


@dataclass
class CallOutcome:
    """一次外部调用的结果摘要。"""

    ok: bool
    degraded_code: DegradedCode = DegradedCode.OK
    latency_ms: float = 0.0
    detail: str = ""

    def to_meta(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"degraded_code": self.degraded_code.value}
        if self.latency_ms:
            out["latency_ms"] = round(self.latency_ms, 2)
        if self.detail:
            out["degraded_detail"] = self.detail[:200]
        return out


class CircuitBreaker:
    """
    简易熔断器（进程内单例，适合单实例部署）。

    - 连续失败达到 threshold 后打开，recovery_seconds 后半开探测。
    """

    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 5,
        recovery_seconds: float = 60.0,
    ):
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_seconds = recovery_seconds
        self._failures = 0
        self._opened_at: Optional[float] = None

    @property
    def is_open(self) -> bool:
        if self._opened_at is None:
            return False
        if (time.monotonic() - self._opened_at) >= self.recovery_seconds:
            self._half_open()
            return False
        return True

    def _half_open(self) -> None:
        self._opened_at = None
        self._failures = max(0, self.failure_threshold - 1)

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._opened_at = time.monotonic()

    def check(self) -> Optional[DegradedCode]:
        if self.is_open:
            return DegradedCode.CIRCUIT_OPEN
        return None

    def before_call(self) -> Optional[CallOutcome]:
        code = self.check()
        if code is not None:
            return CallOutcome(
                ok=False,
                degraded_code=code,
                detail=f"circuit_open:{self.name}",
            )
        return None

    def after_call(self, *, ok: bool, latency_ms: float = 0.0) -> CallOutcome:
        if ok:
            self.record_success()
            return CallOutcome(ok=True, latency_ms=latency_ms)
        self.record_failure()
        return CallOutcome(
            ok=False,
            degraded_code=DegradedCode.SERVICE_UNAVAILABLE,
            latency_ms=latency_ms,
        )


# 熔断器参数从 Config 读取（.env 可覆盖）
_llm_breaker = CircuitBreaker(
    "planner_llm",
    failure_threshold=Config.LLM_BREAKER_FAILURE_THRESHOLD,
    recovery_seconds=Config.LLM_BREAKER_RECOVERY_SECONDS,
)
_bge_breaker = CircuitBreaker(
    "bge_embedding",
    failure_threshold=Config.BGE_BREAKER_FAILURE_THRESHOLD,
    recovery_seconds=Config.BGE_BREAKER_RECOVERY_SECONDS,
)


def get_llm_breaker() -> CircuitBreaker:
    return _llm_breaker


def get_bge_breaker() -> CircuitBreaker:
    return _bge_breaker


def classify_http_exception(exc: BaseException) -> DegradedCode:
    import httpx

    if isinstance(exc, httpx.TimeoutException):
        return DegradedCode.TIMEOUT
    if isinstance(exc, httpx.HTTPStatusError):
        return DegradedCode.HTTP_ERROR
    return DegradedCode.SERVICE_UNAVAILABLE
