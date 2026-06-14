# -*- coding: utf-8 -*-
"""
Pending 状态机（ind-8）：多轮 pending 续接唯一入口。

【调度表 — 按 pending 状态/意图，顺序不可打乱】
  1. CLARIFY_GENERIC  → 合并 anchor + 重跑规则分类
  2. submit_leave_approval → 请假专用（补姓名 / 补天数 / anchor 合并）
  3. submit_reimbursement  → 报销专用（补姓名+DAG / 补费用 / 补参）
  4. 其它 COLLECT_SLOTS    → 通用补姓名 → 原工具意图

无 pending 时的 history 姓名兜底（G5）见 synthesize_pending_from_history。
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from .models import QueryType, IntentResult
from .splitter import split_query
from .exceptions import IntentParseError
from .rules_config import (
    match_reimburse_submit_intent,
    match_unscoped_submit_intent,
)
from .handlers.leave_handler import (
    ensure_leave_end_date,
    is_leave_submit_request,
    parse_leave_submit_params,
    submit_leave_missing_fields,
)
from .handlers.reimburse_handler import (
    parse_reimburse_params,
    compute_reimburse_missing as reimburse_missing_fields,
    merge_reimburse_params_from_history,
)
from .intent_config import PENDING_COMPLETE_CONFIDENCE
from .pending_models import PendingResolutionContext, PendingSnapshot, PendingTransition
from .pending_router import PendingDispatchEntry, build_pending_result
from .pending_policies.generic import transition_clarify_generic as _policy_clarify_generic
from .pending_policies.generic import transition_collect_slots as _policy_collect_slots
from .pending_policies.leave import transition_leave as _policy_leave
from .pending_policies.reimburse import transition_reimburse as _policy_reimburse
from .handlers import attach_anchor
from .person_name import extract_bare_name
from .name_reply_hints import NAME_ASKING_HINTS as _NAME_ASK_HINTS

logger = logging.getLogger(__name__)
def _result(
    *,
    transition: PendingTransition,
    query_type: QueryType,
    primary_intent: Optional[str],
    slots: Dict[str, Any],
    missing: List[str],
    sub_tasks: Optional[List] = None,
    confidence: float = 0.9,
    extra_reasoning: Optional[List[str]] = None,
) -> IntentResult:
    return build_pending_result(
        transition=transition,
        query_type=query_type,
        primary_intent=primary_intent,
        slots=slots,
        missing=missing,
        sub_tasks=sub_tasks,
        confidence=confidence,
        extra_reasoning=extra_reasoning,
    )


def _make_transition_collect_slots(ctx: PendingResolutionContext) -> Optional[IntentResult]:
    return _policy_collect_slots(
        ctx,
        resolve_name_from_reply=resolve_name_from_reply,
        merge_leave_params_from_history=merge_leave_params_from_history,
        reimburse_missing_fields=reimburse_missing_fields,
        ensure_leave_end_date=ensure_leave_end_date,
        submit_leave_missing_fields=submit_leave_missing_fields,
        attach_anchor=attach_anchor,
        match_reimburse_submit_intent=match_reimburse_submit_intent,
        match_unscoped_submit_intent=match_unscoped_submit_intent,
        pending_complete_confidence=PENDING_COMPLETE_CONFIDENCE,
    )


def _make_transition_leave(ctx: PendingResolutionContext) -> Optional[IntentResult]:
    return _policy_leave(
        ctx,
        resolve_name_from_reply=resolve_name_from_reply,
        merge_leave_params_from_history=merge_leave_params_from_history,
        ensure_leave_end_date=ensure_leave_end_date,
        submit_leave_missing_fields=submit_leave_missing_fields,
        attach_anchor=attach_anchor,
        match_reimburse_submit_intent=match_reimburse_submit_intent,
        match_unscoped_submit_intent=match_unscoped_submit_intent,
        is_leave_submit_request=is_leave_submit_request,
        parse_leave_submit_params=parse_leave_submit_params,
        build_result=build_pending_result,
        pending_complete_confidence=PENDING_COMPLETE_CONFIDENCE,
    )


def _make_transition_reimburse(ctx: PendingResolutionContext) -> Optional[IntentResult]:
    return _policy_reimburse(
        ctx,
        resolve_name_from_reply=resolve_name_from_reply,
        reimburse_missing_fields=reimburse_missing_fields,
        parse_reimburse_params=parse_reimburse_params,
        merge_reimburse_params_from_history=merge_reimburse_params_from_history,
        attach_anchor=attach_anchor,
        match_reimburse_submit_intent=match_reimburse_submit_intent,
        clarification_from_handler=_clarification_from_handler,
        build_result=build_pending_result,
        split_query=split_query,
    )


# ---------------------------------------------------------------------------
# 姓名解析（pending / history 共用）
# ---------------------------------------------------------------------------


def resolve_name_from_reply(
    query: str,
    history: Optional[List[dict]],
    known_names: Optional[List[str]] = None,
) -> Optional[str]:
    from services.intent.classifier.rule_based import extract_name

    name = extract_name(query, known_names) or extract_bare_name(query, known_names)
    if name:
        return name
    if history:
        try:
            from services.intent.dialogue_preprocess import is_name_response

            if is_name_response(query, history):
                name = extract_bare_name(query, known_names) or extract_name(
                    query, known_names
                )
                if name:
                    return name
                q = (query or "").strip()
                if q and len(q) <= 20 and not re.search(r"[，。！？,\.!?；;]", q):
                    return q
        except (ValueError, TypeError, AttributeError) as exc:
            from services.intent_trace import trace_stage

            logger.warning(
                "pending_name_reply_failed",
                extra={"error_type": type(exc).__name__, "error": str(exc)[:200]},
            )
            trace_stage("intent_trace_error", stage="name_reply", error=str(exc)[:200])
        except IntentParseError as exc:
            from services.intent_trace import trace_stage

            logger.warning(
                "pending_name_reply_degraded",
                extra={"error_type": type(exc).__name__, "error": str(exc)[:200]},
            )
            trace_stage("intent_trace_error", stage="name_reply", error=str(exc)[:200])
    return None


def merge_leave_params_from_history(
    params: Dict[str, Any],
    history: Optional[List[dict]],
    anchor_query: Optional[str] = None,
) -> Dict[str, Any]:
    merged = dict(params or {})
    if anchor_query and match_unscoped_submit_intent(anchor_query):
        return merged
    if not history:
        return merged
    for msg in reversed(history):
        if msg.get("role") != "user":
            continue
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        parsed = parse_leave_submit_params(content)
        if parsed.get("days") or parsed.get("leave_type") or parsed.get("start_date"):
            merged.update({k: v for k, v in parsed.items() if v is not None})
            break
    return ensure_leave_end_date(merged)


# ---------------------------------------------------------------------------
# Transition handlers
# ---------------------------------------------------------------------------


def _transition_clarify_generic(ctx: PendingResolutionContext) -> Optional[IntentResult]:
    return _policy_clarify_generic(ctx)


def _transition_leave(ctx: PendingResolutionContext) -> Optional[IntentResult]:
    return _make_transition_leave(ctx)


def _transition_reimburse(ctx: PendingResolutionContext) -> Optional[IntentResult]:
    return _make_transition_reimburse(ctx)


def _transition_collect_slots(ctx: PendingResolutionContext) -> Optional[IntentResult]:
    return _make_transition_collect_slots(ctx)



# ---------------------------------------------------------------------------
# 补槽辅助（供 transition handlers 直接返回 ASK_USER / CALL_TOOL）
# ---------------------------------------------------------------------------


def _enter_pending_slots(
    session_id: str,
    intent: str,
    params: Dict[str, Any],
    missing_fields: List[str],
) -> None:
    """向 DM 写入 pending 状态（pending_fsm 层直接控制，不走 plan_from_intent）。"""
    if not session_id:
        return
    from services.dialogue_manager import dm_enter

    dm_enter(session_id, intent, params, missing_fields, reason="pending_fsm_collect")


def _clarification_from_handler(
    intent: str,
    params: Dict[str, Any],
    missing_fields: List[str],
    session_id: str = "",
    *,
    anchor_fallback: str = "",
) -> str:
    """从 Handler 获取追问话术（pending_fsm 层直接使用）。"""
    from services.intent.handlers import (
        get_handler,
        preserve_anchor,
        clarification_question,
    )

    handler = get_handler(intent)
    if handler and hasattr(handler, "clarification_question"):
        question = handler.clarification_question(missing_fields)
    else:
        question = clarification_question(intent, missing_fields)

    if session_id:
        from services.dialogue_manager import dm_enter
        from services.intent.handlers import is_write_tool

        slot_params = preserve_anchor(
            dict(params),
            session_id=session_id,
            fallback_query=anchor_fallback,
        ) if is_write_tool(intent) else dict(params)
        dm_enter(session_id, intent, slot_params, missing_fields, reason="handler_collect")

    return question


# 调度表：(predicate, handler)
_DISPATCH: Tuple[PendingDispatchEntry, ...] = (
    (lambda s: s.is_clarify_generic, _transition_clarify_generic),
    (lambda s: s.intent == "submit_leave_approval", _make_transition_leave),
    (lambda s: s.intent == "submit_reimbursement", _make_transition_reimburse),
    (lambda s: True, _make_transition_collect_slots),
)


def advance_pending(
    query: str,
    pending: Optional[Dict[str, Any]],
    history: Optional[List[dict]] = None,
    known_names: Optional[List[str]] = None,
    session_id: str = "",
) -> Optional[IntentResult]:
    """
    Pending 状态机唯一入口（ind-8）。

    按 _DISPATCH 顺序匹配第一个 handler；handler 返回 None 时继续下一项
    （仅 leave/reimburse 专用 handler 可能返回 None 以 fall through）。
    """
    snap = PendingSnapshot.from_raw(pending)
    if snap is None:
        return None

    for pred, handler in _DISPATCH:
        if not pred(snap):
            continue
        ctx = PendingResolutionContext(
            query=query,
            snap=snap,
            history=list(history or []),
            known_names=known_names,
            session_id=session_id,
        )
        result = handler(ctx)
        if result is not None:
            return result
    return None


# ---------------------------------------------------------------------------
# G5：无 pending 时从 history 合成 pending
# ---------------------------------------------------------------------------


def synthesize_pending_from_history(
    query: str,
    history: Optional[List[dict]],
    known_names: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    if not history:
        return None

    last_assistant = ""
    for msg in reversed(history):
        if msg.get("role") == "assistant":
            last_assistant = msg.get("content") or ""
            break
    if not last_assistant or not any(h in last_assistant for h in _NAME_ASK_HINTS):
        return None

    name = resolve_name_from_reply(query, history, known_names)
    if not name:
        return None

    anchor_query = None
    params: Dict[str, Any] = {}
    for msg in reversed(history):
        if msg.get("role") != "user":
            continue
        content = (msg.get("content") or "").strip()
        if is_leave_submit_request(content):
            anchor_query = content
            params = merge_leave_params_from_history(
                parse_leave_submit_params(content), history
            )
            break
    if not anchor_query or not params.get("days") or not params.get("leave_type"):
        return None

    from services.slot_schema import missing_includes_name

    params = ensure_leave_end_date(dict(params))
    missing = submit_leave_missing_fields(params)
    if not missing_includes_name(missing):
        return None

    params = attach_anchor(params, history=history)
    return {
        "state": "COLLECT_SLOTS",
        "intent": "submit_leave_approval",
        "slots": params,
        "missing": list(missing),
    }


# resume_from_history_name 与 synthesize_pending_from_history 为同义别名
resume_from_history_name = synthesize_pending_from_history


# ---------------------------------------------------------------------------
# 兼容导出：旧 import 路径仍指向新 policy 实现
# ---------------------------------------------------------------------------


def _transition_clarify_generic(ctx: PendingResolutionContext) -> Optional[IntentResult]:
    return _policy_clarify_generic(ctx)


def _transition_leave(ctx: PendingResolutionContext) -> Optional[IntentResult]:
    return _policy_leave(
        ctx,
        resolve_name_from_reply=resolve_name_from_reply,
        merge_leave_params_from_history=merge_leave_params_from_history,
        ensure_leave_end_date=ensure_leave_end_date,
        submit_leave_missing_fields=submit_leave_missing_fields,
        attach_anchor=attach_anchor,
        match_reimburse_submit_intent=match_reimburse_submit_intent,
        match_unscoped_submit_intent=match_unscoped_submit_intent,
        is_leave_submit_request=is_leave_submit_request,
        parse_leave_submit_params=parse_leave_submit_params,
        build_result=build_pending_result,
        pending_complete_confidence=PENDING_COMPLETE_CONFIDENCE,
    )


def _transition_reimburse(ctx: PendingResolutionContext) -> Optional[IntentResult]:
    return _policy_reimburse(
        ctx,
        resolve_name_from_reply=resolve_name_from_reply,
        reimburse_missing_fields=reimburse_missing_fields,
        parse_reimburse_params=parse_reimburse_params,
        merge_reimburse_params_from_history=merge_reimburse_params_from_history,
        attach_anchor=attach_anchor,
        match_reimburse_submit_intent=match_reimburse_submit_intent,
        clarification_from_handler=_clarification_from_handler,
        build_result=build_pending_result,
        split_query=split_query,
    )
