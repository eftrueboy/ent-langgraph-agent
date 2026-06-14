# -*- coding: utf-8 -*-
from services.resilience import CircuitBreaker, DegradedCode, classify_http_exception
import httpx


def test_circuit_opens_after_failures():
    cb = CircuitBreaker("test", failure_threshold=2, recovery_seconds=3600)
    cb.record_failure()
    cb.record_failure()
    assert cb.is_open
    blocked = cb.before_call()
    assert blocked is not None
    assert blocked.degraded_code == DegradedCode.CIRCUIT_OPEN


def test_circuit_recovers_after_success():
    cb = CircuitBreaker("test2", failure_threshold=1, recovery_seconds=0.01)
    cb.record_failure()
    assert cb.is_open
    import time
    time.sleep(0.02)
    assert not cb.is_open
    cb.record_success()
    assert cb.before_call() is None


def test_classify_timeout():
    assert classify_http_exception(httpx.ReadTimeout("t")) == DegradedCode.TIMEOUT
