# -*- coding: utf-8 -*-
"""
统一对话管理（DM）：跨 /ask 状态与多轮意图前置处理。

合并原分散逻辑：
- memory pending（COLLECT_SLOTS / CLARIFY_LEAVE / CLARIFY_GENERIC）
- resolve_contextual_name_reply（history 兜底补槽）
- is_vague_query（模糊句 → LOW_CONFIDENCE）

阶段 A 编排已收敛至 `services.intent.dialogue_context.resolve_before_classify`。

存储仍用 memory_service pending；增加显式 `state` 字段（ind-5）。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

from services.memory_service import (
    clear_pending_intent,
    get_pending_intent,
    set_pending_intent,
)

logger = logging.getLogger(__name__)


class DMState(str, Enum):
    IDLE = "IDLE"
    CLARIFY_LEAVE = "CLARIFY_LEAVE"
    CLARIFY_GENERIC = "CLARIFY_GENERIC"
    COLLECT_SLOTS = "COLLECT_SLOTS"
    CONFIRM = "CONFIRM"


@dataclass
class DialogueState:
    state: DMState
    intent: str
    params: Dict[str, Any]
    missing_fields: List[str]
    ttl_seconds: int = 300
    pending_leave_intent: Optional[str] = None

    @classmethod
    def from_pending(cls, raw: Optional[Dict[str, Any]]) -> Optional["DialogueState"]:
        if not raw:
            return None
        intent = raw.get("intent") or ""
        if not intent:
            return None
        st = raw.get("state")
        if st:
            try:
                dm_state = DMState(st)
            except ValueError:
                dm_state = cls.infer_state(intent, raw.get("params") or {}, raw.get("missing_fields") or [])
        else:
            dm_state = cls.infer_state(intent, raw.get("params") or {}, raw.get("missing_fields") or [])
        return cls(
            state=dm_state,
            intent=intent,
            params=dict(raw.get("params") or {}),
            missing_fields=list(raw.get("missing_fields") or []),
            ttl_seconds=int(raw.get("ttl_seconds") or 300),
            pending_leave_intent=raw.get("pending_leave_intent"),
        )

    @staticmethod
    def infer_state(
        intent: str,
        params: Dict[str, Any],
        missing_fields: List[str],
    ) -> DMState:
        if intent == "CLARIFY_GENERIC":
            return DMState.CLARIFY_GENERIC
        if intent == "submit_leave_approval":
            from services.intent.handlers.leave_handler import (
                is_leave_submit_request,
                parse_leave_submit_params,
            )
            from services.intent.rules_config import AMBIGUOUS_LEAVE_EXACT

            anchor = (params.get("_anchor_query") or "").strip()
            # 仅「我想请假」等模糊句且仍缺类型/日期/天数 → CLARIFY_LEAVE；仅缺姓名 → COLLECT_SLOTS
            if anchor in AMBIGUOUS_LEAVE_EXACT:
                substantive = {"leave_type", "start_date", "days"} & set(
                    missing_fields or []
                )
                if substantive:
                    return DMState.CLARIFY_LEAVE
                return DMState.COLLECT_SLOTS
            if anchor and not is_leave_submit_request(anchor):
                parsed = parse_leave_submit_params(anchor)
                if not parsed.get("days") and {"leave_type", "start_date", "days"}.intersection(
                    missing_fields
                ):
                    return DMState.CLARIFY_LEAVE
        return DMState.COLLECT_SLOTS

    def to_pending_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "state": self.state.value,
            "intent": self.intent,
            "params": self.params,
            "missing_fields": self.missing_fields,
            "ttl_seconds": self.ttl_seconds,
        }
        if self.pending_leave_intent:
            out["pending_leave_intent"] = self.pending_leave_intent
        return out


def dm_get(session_id: str) -> Optional[DialogueState]:
    return DialogueState.from_pending(get_pending_intent(session_id))


def dm_pending_raw(session_id: str) -> Optional[Dict[str, Any]]:
    """返回 Redis/memory 中的 pending 原始 dict（供 classify_intent 使用）。"""
    return get_pending_intent(session_id)


def dm_enter(
    session_id: str,
    intent: str,
    params: Dict[str, Any],
    missing_fields: List[str],
    *,
    dm_state: Optional[DMState] = None,
    ttl_seconds: int = 300,
    reason: str = "",
    pending_leave_intent: Optional[str] = None,
) -> DialogueState:
    """进入/更新 DM 状态（写入 Redis/memory pending）。"""
    from services.slot_schema import normalize_missing_fields

    norm_missing = normalize_missing_fields(intent, missing_fields)
    if dm_state is None:
        dm_state = DialogueState.infer_state(intent, params, norm_missing)
    dlg = DialogueState(
        state=dm_state,
        intent=intent,
        params=dict(params or {}),
        missing_fields=norm_missing,
        ttl_seconds=ttl_seconds,
        pending_leave_intent=pending_leave_intent,
    )
    set_pending_intent(
        session_id,
        dlg.intent,
        dlg.params,
        dlg.missing_fields,
        ttl_seconds=ttl_seconds,
        dm_state=dlg.state.value,
        pending_leave_intent=dlg.pending_leave_intent,
    )
    if reason:
        logger.info(
            "dm_enter",
            extra={
                "session_id": session_id,
                "state": dlg.state.value,
                "intent": intent,
                "reason": reason,
                "missing_fields": list(dlg.missing_fields),
            },
        )
    return dlg


def dm_clear(session_id: str, reason: str = "") -> None:
    if get_pending_intent(session_id):
        clear_pending_intent(session_id)
        if reason:
            logger.info("dm_clear", extra={"session_id": session_id, "reason": reason})


def dm_pre_classify(
    query: str,
    history: Optional[List[dict]] = None,
    pending: Optional[Dict[str, Any]] = None,
    known_names: Optional[List[str]] = None,
):
    """
    规则分类前的 DM 统一入口（委托阶段 A：dialogue_context）。

    Returns:
        IntentResult 若 DM 已裁决；否则 None，走正常 classify 流程。
    """
    from services.intent.dialogue_context import resolve_before_classify
    from services.intent.models import IntentResult

    prep = resolve_before_classify(
        query,
        history=history or [],
        pending=pending,
        known_names=known_names,
    )
    if prep.intent_result is not None:
        logger.info("dm_pre_classify_hit", extra={"resolved_by": prep.resolved_by})
        return prep.intent_result
    return None


def dm_on_tool_success(session_id: str, *, has_next_task: bool = False) -> None:
    """工具成功且本轮无后续 DAG 任务时清除 pending。"""
    if not has_next_task:
        dm_clear(session_id, reason="tool_success")


# 设计文档别名：跨轮续话统一入口（pending → contextual → vague）
dm_continue = dm_pre_classify
