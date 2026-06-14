# -*- coding: utf-8 -*-
"""
低置信度：Planner LLM 语义裁决
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx

from config import Config
from constants import PLANNER_TIMEOUT
from services.resilience import (
    CallOutcome,
    DegradedCode,
    classify_http_exception,
    get_llm_breaker,
)
from .llm_prompts import build_arbitration_messages
from .llm_schema import VALID_TOOLS, validate_arbitration_payload
from .rules_config import get_clarification_message
from .models import IntentResult, QueryType, ConfidenceLevel
from .intent_config import LLM_ARBITRATION_CONFIDENCE, PENDING_COMPLETE_CONFIDENCE

logger = logging.getLogger(__name__)

PLANNER_URL = f"{Config.PLANNER_URL}/chat/completions"

# 兼容旧 import
__all__ = ["VALID_TOOLS", "arbitrate_with_llm"]


def _parse_json_from_text(text: str) -> Dict[str, Any]:
    clean = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.DOTALL)
    clean = re.sub(r"\n```$", "", clean)
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", clean)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return {}


def _call_llm_arbitration(
    messages: List[Dict[str, Any]],
    breaker,
    intent_result: IntentResult,
    extra: Dict[str, Any],
    t0: float,
) -> Tuple[Optional[str], Optional[DegradedCode]]:
    """
    Phase 1: 发送 HTTP 请求到 LLM Planner。

    Returns:
        (raw_response_text, DegradedCode) — DegradedCode 为 None 表示成功
    """
    timeout = httpx.Timeout(connect=5.0, read=PLANNER_TIMEOUT, write=10.0, pool=5.0)
    try:
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            resp = client.post(
                PLANNER_URL,
                json={
                    "model": Config.PLANNER_MODEL,
                    "messages": messages,
                    "temperature": 0.1,
                    "max_tokens": 400,
                },
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code != 200:
                breaker.record_failure()
                extra.update(CallOutcome(
                    ok=False,
                    degraded_code=DegradedCode.HTTP_ERROR,
                    latency_ms=latency_ms,
                    detail=f"status={resp.status_code}",
                ).to_meta())
                return None, DegradedCode.HTTP_ERROR
            raw = resp.json()["choices"][0]["message"]["content"]
            breaker.record_success()
            return raw, None
    except (httpx.HTTPStatusError, httpx.RequestError, json.JSONDecodeError) as e:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        breaker.record_failure()
        deg = classify_http_exception(e)
        tag = "llm_timeout" if deg == DegradedCode.TIMEOUT else f"llm_exception:{type(e).__name__}"
        logger.warning(
            "llm_arbitration_failed",
            extra={
                "degraded_code": deg.value,
                "error_type": type(e).__name__,
                "error": str(e),
                "detail": tag,
            },
        )
        extra.update(CallOutcome(
            ok=False, degraded_code=deg, latency_ms=latency_ms, detail=tag
        ).to_meta())
        return None, deg
    return None, DegradedCode.UNKNOWN


def _dispatch_llm_result(
    raw_data: Dict[str, Any],
    intent_result: IntentResult,
    query: str,
    extra: Dict[str, Any],
    t0: float,
) -> Tuple[IntentResult, Optional[str], Optional[str], str]:
    """
    Phase 2: 解析 LLM 返回的 JSON，决定路由。

    处理路径：
    - ask_user → 返回 ASK_USER
    - tool + 有效工具 → 返回工具 IntentResult
    - tool + 无效工具 → 降级为 RAG_QUERY
    - search / 其他 → 降级为 RAG_QUERY

    Returns:
        (IntentResult, action, thought, note)
    """
    route = (raw_data.get("route") or "search").lower()
    tool = raw_data.get("tool")
    clarification = raw_data.get("clarification") or ""
    reason = raw_data.get("reason") or "LLM 裁决"

    reasoning = list(intent_result.reasoning)
    reasoning.append(f"LLM仲裁: {reason}")

    if route == "ask_user":
        thought = clarification.strip() or (
            "您的问题我还不太确定具体需求，请补充说明："
            "是想查公司制度/流程，还是查某位员工的考勤、薪资、请假等信息？"
        )
        updated = IntentResult(
            query_type=QueryType.LOW_CONFIDENCE,
            primary_intent=None,
            slots=intent_result.slots,
            reasoning=reasoning,
            confidence=intent_result.confidence,
            confidence_level=ConfidenceLevel.LOW,
            rule_scores=intent_result.rule_scores,
            route_transition=intent_result.route_transition,
        )
        return updated, "ASK_USER", thought, "llm_ask_user"

    if route == "tool" and tool in VALID_TOOLS:
        from services.intent.tool_route_guard import validate_tool_invoke

        ok, reject_reason = validate_tool_invoke(query, tool)
        if not ok:
            thought = clarification.strip() or get_clarification_message(
                query, reject_reason
            )
            updated = IntentResult(
                query_type=QueryType.LOW_CONFIDENCE,
                primary_intent=None,
                slots=intent_result.slots,
                reasoning=reasoning + [f"LLM工具被闸门拒绝:{reject_reason}"],
                confidence=intent_result.confidence,
                confidence_level=ConfidenceLevel.LOW,
                rule_scores=intent_result.rule_scores,
                route_transition=intent_result.route_transition,
            )
            return updated, "ASK_USER", thought, "llm_tool_blocked"

        qtype = (
            QueryType.TOOL_ACTION
            if tool == "submit_leave_approval"
            else QueryType.TOOL_QUERY
        )
        missing = []
        if qtype == QueryType.TOOL_QUERY and tool in (
            "query_salary",
            "query_attendance",
            "query_employee_info",
            "get_approval_status",
            "query_leave_balance",
        ):
            if not intent_result.slots.get("name") and not intent_result.slots.get(
                "employee_name"
            ):
                missing = ["name"]
        updated = IntentResult(
            query_type=qtype,
            primary_intent=tool,
            slots=dict(intent_result.slots),
            missing=missing,
            reasoning=reasoning,
            confidence=LLM_ARBITRATION_CONFIDENCE,
            confidence_level=ConfidenceLevel.MEDIUM,
            rule_scores=intent_result.rule_scores,
            route_transition=intent_result.route_transition,
        )
        return updated, None, None, f"llm_tool:{tool}"

    updated = IntentResult(
        query_type=QueryType.RAG_QUERY,
        primary_intent=None,
        slots=intent_result.slots,
        reasoning=reasoning,
        confidence=LLM_ARBITRATION_CONFIDENCE,
        confidence_level=ConfidenceLevel.MEDIUM,
        rule_scores=intent_result.rule_scores,
        route_transition=intent_result.route_transition,
    )
    return updated, None, None, "llm_search"


def arbitrate_with_llm(
    query: str,
    intent_result: IntentResult,
    history: Optional[List[dict]] = None,
) -> Tuple[IntentResult, Optional[str], Optional[str], str, Dict[str, Any]]:
    """
    低置信度时调用 Planner LLM 裁决路由。

    Returns:
        (IntentResult, action 可选 ASK_USER, thought 可选, 说明, 元数据含 degraded_code / llm_latency_ms)
    """
    history = history or []
    extra: Dict[str, Any] = {"degraded_code": DegradedCode.OK.value}
    t0 = time.perf_counter()

    # Phase 0: 断路器检查
    breaker = get_llm_breaker()
    blocked = breaker.before_call()
    if blocked is not None:
        updated, action, thought, note, llm_clarify = _fallback_ask_user(
            intent_result, "llm_circuit_open"
        )
        extra["degraded_code"] = DegradedCode.CIRCUIT_OPEN.value
        return _finish(
            (updated, action, thought, note),
            extra,
            t0,
            degraded=DegradedCode.CIRCUIT_OPEN,
            llm_clarify=llm_clarify,
        )

    # Phase 1: 调用 LLM
    messages = build_arbitration_messages(query, intent_result, history)
    raw, deg = _call_llm_arbitration(messages, breaker, intent_result, extra, t0)
    if deg is not None:
        return _finish(
            _fallback_ask_user(intent_result, deg.value if hasattr(deg, "value") else str(deg)),
            extra,
            t0,
            degraded=deg,
            llm_clarify=_fallback_ask_user(intent_result, deg.value if hasattr(deg, "value") else str(deg))[4],
        )

    # Phase 2: 解析响应
    data = _parse_json_from_text(raw)
    if not data:
        extra["degraded_code"] = DegradedCode.PARSE_ERROR.value
        return _finish(
            _fallback_ask_user(intent_result, "llm_parse_error"),
            extra,
            t0,
            degraded=DegradedCode.PARSE_ERROR,
            llm_clarify=_fallback_ask_user(intent_result, "llm_parse_error")[4],
        )

    ok_schema, schema_errors = validate_arbitration_payload(data)
    if not ok_schema:
        extra["degraded_code"] = DegradedCode.SCHEMA_INVALID.value
        extra["schema_errors"] = schema_errors[:5]
        return _finish(
            _fallback_ask_user(intent_result, "llm_schema_invalid"),
            extra,
            t0,
            degraded=DegradedCode.SCHEMA_INVALID,
            llm_clarify=_fallback_ask_user(intent_result, "llm_schema_invalid")[4],
        )

    # Phase 3: 路由分发
    updated, action, thought, note = _dispatch_llm_result(
        data, intent_result, query, extra, t0
    )
    return _finish((updated, action, thought, note), extra, t0)


def _finish(
    result: Tuple[IntentResult, Optional[str], Optional[str], str],
    extra: Dict[str, Any],
    t0: float,
    degraded: DegradedCode = DegradedCode.OK,
    llm_clarify: Optional[str] = None,
) -> Tuple[IntentResult, Optional[str], Optional[str], str, Dict[str, Any]]:
    if degraded != DegradedCode.OK:
        extra["degraded_code"] = degraded.value
    extra["llm_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    if llm_clarify is not None:
        extra["llm_clarify"] = llm_clarify
    try:
        from services.intent_trace import trace_llm_stage

        trace_llm_stage(
            latency_ms=extra["llm_latency_ms"],
            note=result[3],
            route=result[1] or result[3],
            degraded_code=extra.get("degraded_code"),
        )
    except (OSError, RuntimeError) as exc:
        logger.warning(
            "llm_trace_failed",
            extra={"error_type": type(exc).__name__, "error": str(exc)[:200]},
        )
    return result[0], result[1], result[2], result[3], extra


def _fallback_ask_user(
    intent_result: IntentResult,
    tag: str,
) -> Tuple[IntentResult, Optional[str], Optional[str], str, Optional[str]]:
    """LLM 不可用时低置信度默认澄清"""
    thought = (
        "抱歉，我暂时无法准确理解您的问题。"
        "请说明是要查询公司制度/流程，还是某位员工的考勤、薪资、请假等信息？"
    )
    updated = IntentResult(
        query_type=QueryType.LOW_CONFIDENCE,
        primary_intent=None,
        slots=intent_result.slots,
        reasoning=intent_result.reasoning + [f"LLM降级:{tag}"],
        confidence=intent_result.confidence,
        confidence_level=ConfidenceLevel.LOW,
        rule_scores=intent_result.rule_scores,
        route_transition=intent_result.route_transition,
    )
    return updated, "ASK_USER", thought, tag, thought
