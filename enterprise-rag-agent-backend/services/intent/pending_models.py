# -*- coding: utf-8 -*-
"""Pending 状态机共享模型。"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional


class PendingTransition(str, Enum):
    """结构化 transition id（写入 reasoning，供 trace / 测试）。"""

    CLARIFY_GENERIC = "CLARIFY_GENERIC"
    LEAVE_NAME = "leave_name"
    LEAVE_MERGE = "leave_merge"
    REIMBURSE_NAME = "reimburse_name"
    REIMBURSE_DAG = "reimburse_dag"
    REIMBURSE_SLOTS = "reimburse_slots"
    REIMBURSE_COMPLETE = "reimburse_complete"
    LEAVE_SLOTS = "leave_slots"
    GENERIC_NAME = "generic_name"
    GENERIC_TOOL = "generic_tool"


REASON_TEXT = {
    PendingTransition.CLARIFY_GENERIC: "CLARIFY_GENERIC",
    PendingTransition.LEAVE_NAME: "提交请假(补姓名)",
    PendingTransition.LEAVE_MERGE: "提交请假",
    PendingTransition.REIMBURSE_NAME: "报销提交(补参数)",
    PendingTransition.REIMBURSE_DAG: "报销提交(姓名后走DAG)",
    PendingTransition.REIMBURSE_SLOTS: "报销提交(补费用信息)",
    PendingTransition.REIMBURSE_COMPLETE: "报销提交(完成)",
    PendingTransition.LEAVE_SLOTS: "提交请假(补参数)",
    PendingTransition.GENERIC_NAME: "generic_name",
    PendingTransition.GENERIC_TOOL: "generic_tool",
}


@dataclass(frozen=True)
class PendingSnapshot:
    """从 Redis/memory pending 解析的快照。"""

    state: str
    intent: str
    slots: Dict[str, Any]
    missing: List[str]

    @classmethod
    def from_raw(cls, raw: Optional[Dict[str, Any]]) -> Optional["PendingSnapshot"]:
        if not raw:
            return None
        intent = (raw.get("intent") or "").strip()
        if not intent:
            return None
        slots_val = raw.get("slots") or raw.get("params")
        slots = dict(slots_val) if isinstance(slots_val, dict) else {}
        missing_val = raw.get("missing") or raw.get("missing_fields")
        return cls(
            state=(raw.get("state") or "").strip(),
            intent=intent,
            slots=slots,
            missing=list(missing_val or []),
        )

    @property
    def params(self) -> Dict[str, Any]:
        return self.slots

    @property
    def missing_fields(self) -> List[str]:
        return self.missing

    @property
    def is_clarify_generic(self) -> bool:
        return self.state == "CLARIFY_GENERIC" or self.intent == "CLARIFY_GENERIC"

    @property
    def anchor(self) -> str:
        return (self.slots.get("_anchor_query") or "").strip()

    def to_raw(self) -> Dict[str, Any]:
        return {
            "state": self.state,
            "intent": self.intent,
            "slots": dict(self.slots),
            "missing": list(self.missing),
        }


@dataclass(frozen=True)
class PendingResolutionContext:
    """pending 续接入口的只读上下文。"""

    query: str
    snap: PendingSnapshot
    history: List[dict]
    known_names: Optional[List[str]]
    session_id: str = ""

    @property
    def stripped_query(self) -> str:
        return (self.query or "").strip()
