# -*- coding: utf-8 -*-
"""
结构化意图日志（ind-9）：每条 /ask 可追 resolved_by 与路由决策。

- 启动：LangGraphApp.stream / invoke 入口 begin_intent_trace
- 记录：intent_classifier_node 写入裁决；可选 trace_stage 记录子步骤
- 输出：JSON 行日志（stdout + 可选 JSONL 文件）、SSE metadata.intent
"""
from __future__ import annotations

import json
import logging
import os
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)

_current_trace: ContextVar[Optional["IntentTraceBuilder"]] = ContextVar(
    "intent_trace", default=None
)
_last_by_session: Dict[str, Dict[str, Any]] = {}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_resolved_bucket(resolved_by: Optional[str]) -> str:
    """将 confidence_resolved_by 归并为统计桶。"""
    rb = (resolved_by or "").strip()
    if not rb or rb == "rules":
        return "rules"
    if rb.startswith("rules:"):
        return "rules"
    if rb.startswith("embedding_blocked"):
        return "embedding_blocked"
    if rb.startswith("embedding"):
        return "embedding"
    if rb.startswith("llm"):
        return "llm"
    if rb.startswith("dm") or "dm_pre" in rb:
        return "dm"
    return "other"


class IntentTraceBuilder:
    """单条请求意图追踪（可跨节点追加 stage）。"""

    def __init__(self, session_id: str, query: str, *, trace_id: Optional[str] = None):
        self.trace_id = trace_id or str(uuid4())
        self.session_id = session_id
        self.query = query
        self.started_at = _utc_now()
        self.stages: List[Dict[str, Any]] = []
        self.resolved_by: str = ""
        self.resolved_bucket: str = "rules"
        self.query_type: Optional[str] = None
        self.route_intent: Optional[str] = None
        self.primary_intent: Optional[str] = None
        self.confidence: Optional[float] = None
        self.confidence_level: Optional[str] = None
        self.action: Optional[str] = None
        self.missing_fields: List[str] = []
        self.finished_at: Optional[str] = None
        self.embedding_score: Optional[float] = None
        self.embedding_margin: Optional[float] = None
        self.embedding_latency_ms: Optional[float] = None
        self.llm_latency_ms: Optional[float] = None
        self.degraded_code: Optional[str] = None

    def add_stage(self, name: str, **fields: Any) -> None:
        row = {"at": _utc_now(), "stage": name}
        row.update({k: v for k, v in fields.items() if v is not None})
        self.stages.append(row)

    def set_resolution(
        self,
        *,
        resolved_by: str,
        query_type: Optional[str] = None,
        route_intent: Optional[str] = None,
        primary_intent: Optional[str] = None,
        confidence: Optional[float] = None,
        confidence_level: Optional[str] = None,
        action: Optional[str] = None,
        missing_fields: Optional[List[str]] = None,
    ) -> None:
        self.resolved_by = resolved_by or "rules"
        self.resolved_bucket = parse_resolved_bucket(self.resolved_by)
        if query_type is not None:
            self.query_type = query_type
        if route_intent is not None:
            self.route_intent = route_intent
        if primary_intent is not None:
            self.primary_intent = primary_intent
        if confidence is not None:
            self.confidence = confidence
        if confidence_level is not None:
            self.confidence_level = confidence_level
        if action is not None:
            self.action = action
        if missing_fields is not None:
            self.missing_fields = list(missing_fields)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "query": self.query,
            "started_at": self.started_at,
            "finished_at": self.finished_at or _utc_now(),
            "resolved_by": self.resolved_by,
            "resolved_bucket": self.resolved_bucket,
            "query_type": self.query_type,
            "route_intent": self.route_intent,
            "primary_intent": self.primary_intent,
            "confidence": self.confidence,
            "confidence_level": self.confidence_level,
            "action": self.action,
            "missing_fields": self.missing_fields,
            "stages": self.stages,
            "embedding_score": self.embedding_score,
            "embedding_margin": self.embedding_margin,
            "embedding_latency_ms": self.embedding_latency_ms,
            "llm_latency_ms": self.llm_latency_ms,
            "degraded_code": self.degraded_code,
        }

    def to_public_dict(self) -> Dict[str, Any]:
        """供 SSE / API 暴露的精简字段。"""
        pub = {
            "trace_id": self.trace_id,
            "resolved_by": self.resolved_by,
            "resolved_bucket": self.resolved_bucket,
            "query_type": self.query_type,
            "route_intent": self.route_intent,
            "primary_intent": self.primary_intent,
            "confidence_level": self.confidence_level,
            "action": self.action,
        }
        if self.embedding_score is not None:
            pub["embedding_score"] = self.embedding_score
        if self.llm_latency_ms is not None:
            pub["llm_latency_ms"] = self.llm_latency_ms
        if self.degraded_code and self.degraded_code != "ok":
            pub["degraded_code"] = self.degraded_code
        return pub


def begin_intent_trace(session_id: str, query: str) -> IntentTraceBuilder:
    builder = IntentTraceBuilder(session_id, query)
    _current_trace.set(builder)
    builder.add_stage("request_start", session_id=session_id)
    return builder


def get_current_trace() -> Optional[IntentTraceBuilder]:
    return _current_trace.get()


def trace_stage(name: str, **fields: Any) -> None:
    builder = get_current_trace()
    if builder is not None:
        builder.add_stage(name, **fields)


def trace_embedding_stage(
    scored: Any,
    *,
    note: str,
    latency_ms: Optional[float] = None,
) -> None:
    builder = get_current_trace()
    if builder is None:
        return
    fields: Dict[str, Any] = {"note": note}
    if latency_ms is not None:
        fields["latency_ms"] = round(latency_ms, 2)
        builder.embedding_latency_ms = round(latency_ms, 2)
    if scored is not None:
        fields["best_label"] = getattr(scored, "best_label", None)
        fields["best_score"] = round(getattr(scored, "best_score", 0.0), 4)
        fields["margin"] = round(getattr(scored, "margin", 0.0), 4)
        fields["rule_key"] = getattr(scored, "rule_key", None)
        builder.embedding_score = fields["best_score"]
        builder.embedding_margin = fields["margin"]
        if getattr(scored, "latency_ms", None):
            builder.embedding_latency_ms = round(scored.latency_ms, 2)
            fields["latency_ms"] = builder.embedding_latency_ms
    builder.add_stage("embedding", **fields)


def trace_llm_stage(
    *,
    latency_ms: float,
    note: str,
    route: Optional[str] = None,
    degraded_code: Optional[str] = None,
) -> None:
    builder = get_current_trace()
    if builder is None:
        return
    builder.llm_latency_ms = round(latency_ms, 2)
    if degraded_code and degraded_code != "ok":
        builder.degraded_code = degraded_code
    builder.add_stage(
        "llm_arbitration",
        latency_ms=builder.llm_latency_ms,
        note=note,
        route=route,
        degraded_code=degraded_code,
    )


def record_classifier_resolution(
    intent_result: Any,
    conf_meta: Dict[str, Any],
    route_out: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """intent_classifier_node 完成后写入裁决并落盘。"""
    builder = get_current_trace()
    if builder is None:
        return None

    resolved_by = conf_meta.get("confidence_resolved_by") or "rules"
    # 语义后缀（如 contextual_fill / pending_fill）已废弃，直接写基础值
    if ":" in resolved_by:
        resolved_by = resolved_by.split(":")[0]

    builder.set_resolution(
        resolved_by=resolved_by,
        query_type=getattr(intent_result.query_type, "value", str(intent_result.query_type)),
        route_intent=route_out.get("intent"),
        primary_intent=intent_result.primary_intent,
        confidence=conf_meta.get("confidence", intent_result.confidence),
        confidence_level=conf_meta.get(
            "confidence_level", intent_result.confidence_level.value
        ),
        action=route_out.get("action"),
        missing_fields=route_out.get("missing") or route_out.get("missing_fields") or intent_result.missing,
    )
    builder.add_stage(
        "intent_classifier",
        resolved_by=resolved_by,
        route_intent=route_out.get("intent"),
        query_type=builder.query_type,
    )
    for key in (
        "embedding_score",
        "embedding_margin",
        "embedding_latency_ms",
        "llm_latency_ms",
        "degraded_code",
    ):
        if key in conf_meta and conf_meta[key] is not None:
            val = conf_meta[key]
            setattr(builder, key, val)
            if key == "degraded_code" and val and val != "ok":
                builder.degraded_code = val
    return builder.to_dict()


def record_planner_stage(action: Optional[str], thought: str = "") -> None:
    builder = get_current_trace()
    if builder is None:
        return
    builder.add_stage("planner", action=action, thought=(thought or "")[:200])
    if action:
        builder.action = action


def emit_intent_trace(builder: Optional[IntentTraceBuilder] = None) -> Optional[Dict[str, Any]]:
    """写出 JSON 日志并缓存本会话最近一条。"""
    b = builder or get_current_trace()
    if b is None:
        return None

    b.finished_at = _utc_now()
    record = b.to_dict()
    _last_by_session[b.session_id] = record

    from utils.log_sanitize import sanitize_record_for_log

    safe_record = sanitize_record_for_log(record)

    if os.getenv("INTENT_TRACE_STDOUT", "true").lower() not in ("0", "false", "no"):
        line = json.dumps(safe_record, ensure_ascii=False)
        logger.info("intent_trace_emit", extra={"trace_line": line, "trace_id": b.trace_id, "session_id": b.session_id})

    path = os.getenv("INTENT_TRACE_JSONL", "").strip()
    if path:
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(safe_record, ensure_ascii=False) + "\n")
        except OSError as e:
            logger.warning(
                "intent_trace_jsonl_write_failed",
                extra={"path": path, "error_type": type(e).__name__, "error": str(e)},
            )

    return record


def finish_intent_trace() -> Optional[Dict[str, Any]]:
    """请求结束：若尚未 emit，补发一次。"""
    builder = get_current_trace()
    if builder is None:
        return None
    if not builder.finished_at:
        builder.add_stage("request_end")
    record = emit_intent_trace(builder)
    _current_trace.set(None)
    return record


def get_last_trace(session_id: str) -> Optional[Dict[str, Any]]:
    return _last_by_session.get(session_id)


def infer_dm_resolved_by(intent_result: Any) -> str:
    """dm_pre_classify 短路时的 resolved_by 推断（优先结构化字段）。

    语义后缀（如 contextual_fill / pending_fill）不再写入 resolved_by，
    因为 ResolvedBy 枚举只接受基础值。语义信息保留在 reasoning 字段中。
    """
    from services.intent.pending_fsm import PendingTransition

    drb = getattr(intent_result, "dialogue_resolved_by", None)
    if drb == "vague":
        return "clarify"
    if drb == "contextual_rag":
        return "contextual"

    rt = getattr(intent_result, "route_transition", None)
    if rt == PendingTransition.CLARIFY_GENERIC.value:
        return "clarify"
    if rt == "contextual_rag":
        return "contextual"

    for line in intent_result.reasoning or []:
        s = str(line)
        if "模糊" in s or "vague" in s.lower():
            return "clarify"

    return "rules"
