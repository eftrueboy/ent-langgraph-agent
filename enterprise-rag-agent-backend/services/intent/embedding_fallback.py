# -*- coding: utf-8 -*-
"""
中置信度：Embedding 语义兜底（ind-8）

- 多句原型 + max 相似度（data/embedding_prototypes.yaml）
- 阈值从配置读取，由 calibrate_embedding.py 校准写回
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import httpx

from config import Config
from .embedding_config import (
    get_prototype_query_types,
    get_prototype_texts,
    get_thresholds,
    merged_prototype_blob,
)
from .models import IntentResult, QueryType, ConfidenceLevel
from .rules_config import (
    match_strong_rag_phrase,
    match_strong_tool_phrase,
    is_process_inquiry,
    match_unscoped_submit_intent,
    has_leave_action_context,
)
from .handlers.checkers import is_leave_submit_request

logger = logging.getLogger(__name__)

EMBED_TIMEOUT = 20.0

# 兼容旧 import / 测试
INTENT_PROTOTYPES: Dict[str, str] = {}
PROTOTYPE_TO_QUERY_TYPE: Dict[str, QueryType] = {}


def _refresh_legacy_exports() -> None:
    global INTENT_PROTOTYPES, PROTOTYPE_TO_QUERY_TYPE
    texts = get_prototype_texts()
    INTENT_PROTOTYPES = {k: merged_prototype_blob(k) for k in texts}
    PROTOTYPE_TO_QUERY_TYPE = get_prototype_query_types()


_refresh_legacy_exports()

SEARCH_PROCESS_PROTOTYPE = INTENT_PROTOTYPES.get("SEARCH", "")
SUBMIT_LEAVE_PROTOTYPE = INTENT_PROTOTYPES.get("submit_leave_approval", "")


@dataclass
class EmbeddingScoreRow:
    label: str
    score: float


@dataclass
class EmbeddingScoreResult:
    query: str
    rule_key: str
    scores: List[EmbeddingScoreRow]
    best_label: str
    best_score: float
    second_score: float
    margin: float
    latency_ms: float = 0.0


def _cosine(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _embed_texts(texts: List[str]) -> Tuple[Optional[List[List[float]]], float]:
    from services.resilience import classify_http_exception, get_bge_breaker

    url = f"{Config.BGE_URL}/embeddings"
    t0 = time.perf_counter()
    breaker = get_bge_breaker()
    blocked = breaker.before_call()
    if blocked is not None:
        return None, (time.perf_counter() - t0) * 1000.0

    timeout = httpx.Timeout(connect=5.0, read=EMBED_TIMEOUT, write=10.0, pool=5.0)
    try:
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            resp = client.post(
                url,
                json={"model": "bge-m3", "input": texts},
            )
            resp.raise_for_status()
            data = resp.json().get("data", [])
            vecs = [
                item["embedding"]
                for item in sorted(data, key=lambda x: x.get("index", 0))
            ]
            breaker.record_success()
            return vecs, (time.perf_counter() - t0) * 1000.0
    except (httpx.HTTPStatusError, httpx.RequestError, json.JSONDecodeError, KeyError) as e:
        breaker.record_failure()
        deg = classify_http_exception(e)
        logger.warning(
            "embedding_service_failed",
            extra={"degraded_code": deg.value, "error_type": type(e).__name__, "error": str(e)},
        )
        return None, (time.perf_counter() - t0) * 1000.0


# 原型向量缓存: label -> list[vector]
_prototype_vectors: Optional[Dict[str, List[List[float]]]] = None


def clear_prototype_cache() -> None:
    global _prototype_vectors
    _prototype_vectors = None
    _refresh_legacy_exports()


def _ensure_prototype_vectors() -> Optional[Dict[str, List[List[float]]]]:
    global _prototype_vectors
    if _prototype_vectors is not None:
        return _prototype_vectors

    texts_map = get_prototype_texts()
    if not texts_map:
        return None

    flat: List[str] = []
    index: List[Tuple[str, int]] = []
    for label, sentences in texts_map.items():
        for i, sent in enumerate(sentences):
            flat.append(sent)
            index.append((label, i))

    vectors, _lat = _embed_texts(flat)
    if not vectors or len(vectors) != len(flat):
        return None

    by_label: Dict[str, List[List[float]]] = {k: [] for k in texts_map}
    for (label, _), vec in zip(index, vectors):
        by_label[label].append(vec)
    _prototype_vectors = by_label
    return _prototype_vectors


def _rule_key(intent_result: IntentResult) -> str:
    rule_intent = intent_result.primary_intent or "SEARCH"
    if rule_intent not in get_prototype_texts():
        return "SEARCH"
    return rule_intent


def score_query_prototypes(
    query: str,
    intent_result: IntentResult,
    *,
    prototype_vectors: Optional[Dict[str, List[List[float]]]] = None,
) -> Optional[EmbeddingScoreResult]:
    """
    计算 query 对各意图原型的 max 相似度（供校准与 resolve 共用）。
    """
    texts_map = get_prototype_texts()
    labels = list(texts_map.keys())
    if not labels:
        return None

    t0 = time.perf_counter()
    q_vecs, q_lat = _embed_texts([query])
    if not q_vecs:
        return None
    q_vec = q_vecs[0]
    latency_ms = q_lat

    pv = prototype_vectors if prototype_vectors is not None else _ensure_prototype_vectors()
    if not pv:
        return None

    rows: List[EmbeddingScoreRow] = []
    for label in labels:
        proto_vecs = pv.get(label) or []
        if not proto_vecs:
            continue
        sim = max(_cosine(q_vec, v) for v in proto_vecs)
        rows.append(EmbeddingScoreRow(label=label, score=sim))

    if not rows:
        return None

    rows.sort(key=lambda r: r.score, reverse=True)
    best = rows[0]
    second = rows[1].score if len(rows) > 1 else 0.0
    return EmbeddingScoreResult(
        query=query,
        rule_key=_rule_key(intent_result),
        scores=rows,
        best_label=best.label,
        best_score=best.score,
        second_score=second,
        margin=best.score - second,
        latency_ms=latency_ms,
    )


def _emit_embedding_trace(
    scored: Optional[EmbeddingScoreResult],
    *,
    note: str,
    latency_ms: Optional[float] = None,
) -> None:
    try:
        from services.intent_trace import trace_embedding_stage

        trace_embedding_stage(scored, note=note, latency_ms=latency_ms)
    except (OSError, RuntimeError) as exc:
        logger.warning(
            "embedding_trace_failed",
            extra={"error_type": type(exc).__name__, "error": str(exc)[:200]},
        )


def _embedding_extra(scored: Optional[EmbeddingScoreResult], note: str) -> Dict[str, Any]:
    from services.resilience import DegradedCode

    extra: Dict[str, Any] = {"embedding_note": note}
    if scored is None and "不可用" in note:
        extra["degraded_code"] = DegradedCode.SERVICE_UNAVAILABLE.value
    elif scored is None and note.startswith("embedding_skipped"):
        extra["degraded_code"] = DegradedCode.OK.value
    if scored is not None:
        extra.update(
            {
                "embedding_score": round(scored.best_score, 4),
                "embedding_margin": round(scored.margin, 4),
                "embedding_best_label": scored.best_label,
                "embedding_latency_ms": round(scored.latency_ms, 2),
            }
        )
    return extra


def _finish_embedding(
    intent_result: IntentResult,
    scored: Optional[EmbeddingScoreResult],
    note: str,
    extra_override: Optional[Dict[str, Any]] = None,
) -> Tuple[IntentResult, str, Dict[str, Any]]:
    _emit_embedding_trace(scored, note=note, latency_ms=(scored.latency_ms if scored else None))
    extra = _embedding_extra(scored, note)
    if extra_override:
        extra.update(extra_override)
    return intent_result, note, extra


def passes_similarity_gate(
    query: str,
    best_label: str,
    best_score: float,
    margin: float,
    thresholds: Optional[Dict[str, float]] = None,
) -> bool:
    """是否满足覆盖规则的相似度阈值（含请假特例）。"""
    th = thresholds or get_thresholds()
    sim_th = th["sim_threshold"]
    sim_margin = th["sim_margin"]
    leave_min = th["leave_submit_min_score"]

    if best_score >= sim_th and margin >= sim_margin:
        return True
    if (
        is_leave_submit_request(query)
        and best_label == "submit_leave_approval"
        and best_score >= leave_min
    ):
        return True
    return False


def resolve_with_embedding(
    query: str,
    intent_result: IntentResult,
) -> Tuple[IntentResult, str, Dict[str, Any]]:
    """
    对中置信度结果做语义辅助选路。

    Returns:
        (更新后的 IntentResult, 处理说明, 可观测性字段 embedding_*)
    """
    # 延迟导入避免循环依赖
    from services.intent.llm_schema import EXECUTABLE_TOOLS, is_executable_tool

    if intent_result.primary_intent == "HYBRID":
        return _finish_embedding(intent_result, None, "embedding_skipped:hybrid")

    if intent_result.query_type == QueryType.LOW_CONFIDENCE:
        return _finish_embedding(intent_result, None, "embedding_skipped:low_confidence")

    has_tool_sub = any(
        st.route == "tool" for st in (intent_result.sub_tasks or [])
    )
    if (match_strong_rag_phrase(query) or is_process_inquiry(query)) and not has_tool_sub:
        if intent_result.query_type != QueryType.RAG_QUERY:
            reasoning = list(intent_result.reasoning)
            reasoning.append("强RAG Phrase/流程咨询，优先知识库检索")
            intent_result = IntentResult(
                query_type=QueryType.RAG_QUERY,
                primary_intent=None,
                slots=dict(intent_result.slots),
                missing=[],
                reasoning=reasoning,
                sub_tasks=intent_result.sub_tasks,
                confidence=intent_result.confidence,
                confidence_level=ConfidenceLevel.HIGH,
                rule_scores=intent_result.rule_scores,
                route_transition=intent_result.route_transition,
            )
        return _finish_embedding(intent_result, None, "embedding_blocked:流程咨询优先RAG")

    if is_process_inquiry(query) and not is_leave_submit_request(query):
        if intent_result.query_type != QueryType.RAG_QUERY:
            reasoning = list(intent_result.reasoning)
            reasoning.append("流程咨询，Embedding 不导向提交请假")
            intent_result = IntentResult(
                query_type=QueryType.RAG_QUERY,
                primary_intent=None,
                slots=dict(intent_result.slots),
                missing=[],
                reasoning=reasoning,
                sub_tasks=intent_result.sub_tasks,
                confidence=intent_result.confidence,
                confidence_level=ConfidenceLevel.HIGH,
                rule_scores=intent_result.rule_scores,
                route_transition=intent_result.route_transition,
            )
        return _finish_embedding(intent_result, None, "embedding_blocked:流程咨询远离submit")

    # 【新增】无域提交保护：即使 embedding 匹配到写工具，也必须保持 LOW_CONFIDENCE 以追问
    if match_unscoped_submit_intent(query):
        return _finish_embedding(intent_result, None, "embedding_blocked:无域提交保持clarify")

    if match_strong_tool_phrase(query):
        if match_unscoped_submit_intent(query):
            return _finish_embedding(
                intent_result, None, "embedding_blocked:无域提交需澄清"
            )
        if has_leave_action_context(query):
            if intent_result.query_type != QueryType.TOOL_ACTION:
                reasoning = list(intent_result.reasoning)
                reasoning.append("强Tool Phrase+请假语境，优先执行请假提交")
                intent_result = IntentResult(
                    query_type=QueryType.TOOL_ACTION,
                    primary_intent="submit_leave_approval",
                    slots=dict(intent_result.slots),
                    missing=intent_result.missing,
                    reasoning=reasoning,
                    sub_tasks=intent_result.sub_tasks,
                    confidence=intent_result.confidence,
                    confidence_level=ConfidenceLevel.HIGH,
                    rule_scores=intent_result.rule_scores,
                    route_transition=intent_result.route_transition,
                )
            return _finish_embedding(intent_result, None, "embedding_blocked:强Tool+请假")
        return _finish_embedding(intent_result, None, "embedding_blocked:无域提交需澄清")

    scored = score_query_prototypes(query, intent_result)
    if scored is None:
        from services.resilience import DegradedCode

        return _finish_embedding(
            intent_result,
            None,
            "embedding_skipped:服务不可用",
            extra_override={"degraded_code": DegradedCode.SERVICE_UNAVAILABLE.value},
        )

    best_label = scored.best_label
    best_score = scored.best_score
    rule_key = scored.rule_key

    logger.info(
        "embedding_similarity_scored",
        extra={
            "best_label": best_label,
            "best_score": round(best_score, 4),
            "rule_key": rule_key,
            "margin": round(scored.margin, 4),
            "prototype_count": sum(len(get_prototype_texts().get(k, [])) for k in get_prototype_texts()),
        },
    )

    if not passes_similarity_gate(query, best_label, best_score, scored.margin):
        return _finish_embedding(
            intent_result, scored, f"embedding_kept:相似度不足({best_score:.3f})"
        )

    if best_label == rule_key:
        return _finish_embedding(
            intent_result, scored, f"embedding_agree:与规则一致({best_label})"
        )

    # 与 RAG→Tool guard（line 319）对称：embedding 建议 TOOL_ACTION 时，
    # 若 query 是流程咨询则硬阻断，防止语义相似度误导操作意图
    if best_label in EXECUTABLE_TOOLS and is_process_inquiry(query):
        return _finish_embedding(intent_result, scored, "embedding_blocked:流程咨询不得覆盖为操作意图")

    qt_map = get_prototype_query_types()
    new_type = qt_map.get(best_label, QueryType.RAG_QUERY)
    reasoning = list(intent_result.reasoning)
    reasoning.append(
        f"Embedding兜底: {rule_key} -> {best_label} (sim={best_score:.3f})"
    )

    params = dict(intent_result.slots)
    if new_type == QueryType.TOOL_ACTION:
        primary = best_label if best_label in EXECUTABLE_TOOLS else None
        if not primary:
            return _finish_embedding(
                intent_result, scored, "embedding_blocked:非白名单写操作"
            )
    elif new_type == QueryType.RAG_QUERY:
        primary = None
    else:
        primary = best_label if is_executable_tool(best_label) else None
        if new_type == QueryType.TOOL_QUERY and not primary:
            return _finish_embedding(
                intent_result, scored, "embedding_blocked:非白名单读工具"
            )

    updated = IntentResult(
        query_type=new_type,
        primary_intent=primary,
        slots=params,
        missing=intent_result.missing,
        reasoning=reasoning,
        sub_tasks=intent_result.sub_tasks,
        confidence=intent_result.confidence,
        confidence_level=ConfidenceLevel.MEDIUM,
        rule_scores=intent_result.rule_scores,
        route_transition=intent_result.route_transition,
    )
    # 注意：工具调用的最终验证在 guardrails/tool_guard.py 中进行
    return _finish_embedding(
        updated, scored, f"embedding_override:{rule_key}->{best_label}"
    )
