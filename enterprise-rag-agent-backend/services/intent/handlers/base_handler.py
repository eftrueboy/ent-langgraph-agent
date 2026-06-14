# -*- coding: utf-8 -*-
"""
写操作处理器基类（Handler 模式）。

【设计原则】
- 每个写工具对应一个 Handler，实现统一的接口
- 新增工具只需实现一个新 Handler 并注册即可
- 所有参数解析、缺失计算、追问话术集中管理

【使用方式】
```python
from services.intent.handlers.registry import HANDLER_REGISTRY

handler = HANDLER_REGISTRY.get("submit_leave_approval")
if handler:
    params = handler.parse_params(query)
    missing = handler.missing_fields(params)
    question = handler.clarification_question(missing)
```
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from services.intent.models_contract import IntentResult

# 工具名称常量
TOOL_SUBMIT_LEAVE = "submit_leave_approval"
TOOL_SUBMIT_REIMBURSE = "submit_reimbursement"

WRITE_TOOLS = frozenset({TOOL_SUBMIT_LEAVE, TOOL_SUBMIT_REIMBURSE})


def is_write_tool(intent: str) -> bool:
    """判断是否为写工具（请假/报销）。"""
    return intent in WRITE_TOOLS


def is_pending_write_tool(pending: Optional[Dict[str, Any]]) -> bool:
    """
    判断 pending 是否是写工具（请假/报销）的 pending。

    用于 rewrite 跳过等场景：pending 是写工具时，追问回复不应被 rewrite。
    """
    if not pending:
        return False
    return pending.get("intent") in WRITE_TOOLS


# HYBRID 路径中 RAG 先行的关键词（route_map 和 rule_based 共用）
RAG_FIRST_KEYWORDS = frozenset({
    "制度", "规范", "标准", "规定", "流程", "怎么", "如何",
    "报销", "请假", "加班", "考勤",
})

# 复合意图
COMPOSITE_ROUTE_INTENTS = frozenset({"HYBRID", "MULTI_TOOL", "DEPENDENT_TASKS"})


class BaseToolHandler(ABC):
    """
    写操作处理器基类。

    所有写工具必须实现以下抽象方法：
    - tool_name: 工具名称
    - required_slots: 必填槽位
    - optional_slots: 选填槽位
    - parse_params: 从用户输入解析槽位
    - missing_fields: 计算缺失槽位
    - clarification_question: 生成追问话术
    """

    # 子类必须设置
    tool_name: str = ""
    required_slots: List[str] = []
    optional_slots: List[str] = []

    # 锚点参数名（用于多轮对话状态恢复）
    ANCHOR_PARAM: str = "_anchor_query"

    @abstractmethod
    def parse_params(self, query: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        从用户输入解析槽位参数。

        Args:
            query: 用户当前输入
            context: 额外上下文（可选）

        Returns:
            Dict[str, Any]: 解析后的槽位字典
        """
        ...

    @abstractmethod
    def missing_fields(self, params: Dict[str, Any]) -> List[str]:
        """
        计算当前参数的缺失槽位。

        Args:
            params: 当前已填充的槽位

        Returns:
            List[str]: 缺失的必填槽位列表
        """
        ...

    @abstractmethod
    def clarification_question(self, missing: List[str]) -> str:
        """
        根据缺失槽位生成追问话术。

        Args:
            missing: 缺失的槽位列表

        Returns:
            str: 追问话术
        """
        ...

    @abstractmethod
    def validate(self, params: Dict[str, Any]) -> bool:
        """
        验证参数是否完整有效。

        Args:
            params: 槽位字典

        Returns:
            bool: 是否有效
        """
        ...

    # =========================================================================
    # 锚点管理（来自 write_action_flow.py）
    # =========================================================================

    def is_valid_anchor(self, content: str) -> bool:
        """
        判断是否为有效锚点。

        锚点须为首轮写操作意图，不能是补槽短回复。
        """
        from services.intent.rules_config import (
            AMBIGUOUS_LEAVE_EXACT,
            match_reimburse_submit_intent,
            has_leave_action_context,
        )
        from services.intent.handlers.checkers import is_leave_submit_request

        text = (content or "").strip()
        if not text:
            return False
        if match_reimburse_submit_intent(text):
            return True
        if text in AMBIGUOUS_LEAVE_EXACT:
            return True
        if is_leave_submit_request(text) or has_leave_action_context(text):
            return True
        return False

    def recover_anchor(
        self,
        params: Optional[Dict[str, Any]] = None,
        pending: Optional[Dict[str, Any]] = None,
        history: Optional[List[dict]] = None,
    ) -> str:
        """
        从 params / pending / 历史中恢复有效锚点句。
        """
        candidates: List[str] = []

        if params:
            a = (params.get(self.ANCHOR_PARAM) or "").strip()
            if a:
                candidates.append(a)

        if pending:
            pa = ((pending.get("params") or {}).get(self.ANCHOR_PARAM) or "").strip()
            if pa:
                candidates.append(pa)

        for msg in history or []:
            if msg.get("role") != "user":
                continue
            content = (msg.get("content") or "").strip()
            if content:
                candidates.append(content)

        for anchor in candidates:
            if self.is_valid_anchor(anchor):
                return anchor
        return ""

    def preserve_anchor(
        self,
        params: Dict[str, Any],
        *,
        session_id: Optional[str] = None,
        fallback_query: str = "",
    ) -> Dict[str, Any]:
        """
        保留有效 anchor，禁止用补槽短句覆盖。
        """
        from services.dialogue_manager import dm_pending_raw

        out = dict(params or {})
        current = (out.get(self.ANCHOR_PARAM) or "").strip()
        if self.is_valid_anchor(current):
            out[self.ANCHOR_PARAM] = current
            return out

        if session_id:
            prior = dm_pending_raw(session_id)
            prior_anchor = ((prior or {}).get("params") or {}).get(self.ANCHOR_PARAM) or ""
            if self.is_valid_anchor(prior_anchor):
                out[self.ANCHOR_PARAM] = prior_anchor.strip()
                return out

        fallback = (fallback_query or "").strip()
        if self.is_valid_anchor(fallback):
            out[self.ANCHOR_PARAM] = fallback
        else:
            out.pop(self.ANCHOR_PARAM, None)
        return out

    def attach_anchor(
        self,
        params: Dict[str, Any],
        *,
        pending: Optional[Dict[str, Any]] = None,
        history: Optional[List[dict]] = None,
    ) -> Dict[str, Any]:
        """pending 续接后写回 params（含 _anchor_query）。"""
        out = dict(params or {})
        anchor = self.recover_anchor(params=out, pending=pending, history=history)
        if anchor:
            out[self.ANCHOR_PARAM] = anchor
        return out

    def with_initial_anchor(self, params: Dict[str, Any], anchor_query: str) -> Dict[str, Any]:
        """首轮识别写操作时绑定锚点。"""
        out = dict(params or {})
        if self.is_write_tool() and self.is_valid_anchor(anchor_query):
            out[self.ANCHOR_PARAM] = anchor_query.strip()
        return out

    def strip_internal_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """工具调用前移除内部字段。"""
        out = dict(params or {})
        out.pop(self.ANCHOR_PARAM, None)
        return out

    # =========================================================================
    # 槽位操作
    # =========================================================================

    def merge_params(
        self,
        current: Dict[str, Any],
        updates: Dict[str, Any],
    ) -> Dict[str, Any]:
        """合并参数（当前 + 增量更新）。"""
        merged = dict(current)
        merged.update(updates)
        return merged

    def merge_from_history(
        self,
        params: Dict[str, Any],
        history: Optional[List[dict]] = None,
    ) -> Dict[str, Any]:
        """从对话历史中恢复缺失参数。"""
        return params

    def normalize_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """规范化参数（子类可重写）。"""
        return dict(params)

    def enrich_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """丰富参数（子类可重写）。"""
        return dict(params)

    def is_write_tool(self) -> bool:
        """判断是否为写操作工具。"""
        return self.tool_name in WRITE_TOOLS

    def get_all_slots(self) -> List[str]:
        """获取所有槽位（必填 + 选填）。"""
        return self.required_slots + self.optional_slots

    def is_ready(self, params: Dict[str, Any]) -> bool:
        """判断参数是否已齐（可执行）。"""
        return not self.missing_fields(params)

    # =========================================================================
    # 便捷方法
    # =========================================================================

    def to_understanding(
        self,
        intent_result: "IntentResult",
        conf_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """将 IntentResult 转换为理解状态。"""
        understanding = intent_result.to_understanding(conf_meta)
        return understanding.to_dict()

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} tool_name={self.tool_name}>"


# =============================================================================
# 工具函数（来自 write_action_flow.py）
# =============================================================================

def is_write_tool(intent: Optional[str]) -> bool:
    """判断是否为写操作工具。"""
    return bool(intent) and intent in WRITE_TOOLS


def attach_anchor(
    params: Dict[str, Any],
    *,
    pending: Optional[Dict[str, Any]] = None,
    history: Optional[List[dict]] = None,
) -> Dict[str, Any]:
    """
    pending 续接后写回 params（含 _anchor_query）。

    使用 leave handler 作为默认实现。
    """
    from services.intent.handlers.registry import get_handler

    handler = get_handler("submit_leave_approval")
    if handler:
        return handler.attach_anchor(params, pending=pending, history=history)
    return dict(params or {})


def preserve_anchor(
    params: Dict[str, Any],
    *,
    session_id: Optional[str] = None,
    fallback_query: str = "",
) -> Dict[str, Any]:
    """
    保留有效 anchor，禁止用补槽短句覆盖。

    使用 leave handler 作为默认实现。
    """
    from services.intent.handlers.registry import get_handler

    handler = get_handler("submit_leave_approval")
    if handler:
        return handler.preserve_anchor(params, session_id=session_id, fallback_query=fallback_query)
    return dict(params or {})


def is_slot_fill_continuation(
    intent: str,
    params: Dict[str, Any],
    missing_fields: Optional[List[str]] = None,
    *,
    sub_tasks: Optional[List[Any]] = None,
) -> bool:
    """多轮补槽续接：仍缺槽或已有姓名待补其它字段。"""
    from services.slot_schema import get_person_name

    if intent == "DEPENDENT_TASKS":
        return bool(sub_tasks)
    if intent in COMPOSITE_ROUTE_INTENTS:
        if list(missing_fields or []):
            return True
    if not is_write_tool(intent):
        return False
    missing = list(missing_fields or [])
    if missing:
        return True
    if get_person_name(params) and compute_missing_fields(intent, params):
        return True
    return False


def is_slot_fill_continuation_route(route: Dict[str, Any]) -> bool:
    """route 字典版（tool_route_guard / 测试兼容）。"""
    return is_slot_fill_continuation(
        route.get("intent") or "",
        route.get("slots") or {},
        route.get("missing"),
        sub_tasks=route.get("sub_tasks"),
    )


def compute_missing_fields(intent: str, params: Dict[str, Any]) -> List[str]:
    """写操作必填槽位（统一入口）。"""
    from services.intent.handlers import get_handler

    handler = get_handler(intent)
    if handler:
        return handler.missing_fields(params)
    return []


def merge_slot_from_reply(
    intent: str,
    params: Dict[str, Any],
    query: str,
    history: Optional[List[dict]] = None,
) -> Dict[str, Any]:
    """将本轮用户回复合并进已有 params（含 history 回填）。"""
    from services.intent.handlers import get_handler

    handler = get_handler(intent)
    if handler and hasattr(handler, "merge_slot_from_reply"):
        return handler.merge_slot_from_reply(params, query, history)
    return params


def clarification_question(intent: str, missing_fields: List[str]) -> str:
    """生成追问话术（统一入口）。

    优先使用 Handler 的 clarification_question 方法。
    所有读/写工具都应注册 Handler，由 Handler 提供追问话术。
    """
    from services.intent.handlers import get_handler

    handler = get_handler(intent)
    if handler:
        return handler.clarification_question(missing_fields)

    # 不应该有未注册 Handler 的情况，因为 registry 初始化时已全部注册
    return f"请补充以下信息：{', '.join(missing_fields)}，以便我帮您处理。"


def enter_slot_collection(
    session_id: str,
    intent: str,
    params: Dict[str, Any],
    missing_fields: List[str],
    *,
    anchor_fallback: str = "",
    reason: str = "collect_slots",
    ttl_seconds: int = 300,
    dm_state=None,
    pending_intent: Optional[str] = None,
) -> str:
    """
    写入 pending 并返回本轮追问话术。

    pending_intent: 实际待完成的意图（用于「查余额但实际是想请假」等降级场景），
                    会写入 dm_enter.dm_state 以便后续 contextual_fill 恢复。
    """
    from services.dialogue_manager import dm_enter

    slot_params = dict(params or {})
    if is_write_tool(intent):
        from services.intent.handlers import get_handler
        handler = get_handler(intent)
        if handler:
            slot_params = handler.preserve_anchor(
                slot_params,
                session_id=session_id,
                fallback_query=anchor_fallback,
            )

    dm_enter(
        session_id,
        intent,
        slot_params,
        missing_fields,
        ttl_seconds=ttl_seconds,
        reason=reason,
        dm_state=dm_state,
        pending_leave_intent=pending_intent if pending_intent and pending_intent != intent else None,
    )

    return clarification_question(intent, missing_fields)


def enter_leave_clarify(session_id: str, anchor_query: str) -> None:
    """「我想请假」澄清 → 等待用户补充请假类型/日期。"""
    from services.dialogue_manager import DMState, dm_enter
    from services.intent.handlers import get_handler

    handler = get_handler("submit_leave_approval")
    if handler:
        params = handler.with_initial_anchor(
            {BaseToolHandler.ANCHOR_PARAM: anchor_query},
            anchor_query,
        )
    else:
        params = {BaseToolHandler.ANCHOR_PARAM: anchor_query}

    dm_enter(
        session_id,
        "submit_leave_approval",
        params,
        ["leave_type", "start_date", "days"],
        dm_state=DMState.CLARIFY_LEAVE,
        ttl_seconds=600,
        reason="clarify_leave",
    )


def enter_clarify_generic(session_id: str, anchor_query: str) -> None:
    """模糊句澄清（G2）→ 下轮以 anchor + 用户补充重新分类。"""
    from services.dialogue_manager import DMState, dm_enter

    dm_enter(
        session_id,
        "CLARIFY_GENERIC",
        {BaseToolHandler.ANCHOR_PARAM: anchor_query.strip()},
        [],
        dm_state=DMState.CLARIFY_GENERIC,
        ttl_seconds=600,
        reason="clarify_generic",
    )


def build_guard_route(
    intent: str,
    params: Dict[str, Any],
    missing_fields: Optional[List[str]] = None,
    *,
    sub_tasks: Optional[List[Any]] = None,
    route_transition: Optional[str] = None,
) -> Dict[str, Any]:
    """供 check_tool_execution_allowed 使用的路由快照。"""
    slots = dict(params or {})
    missing = list(missing_fields or [])
    out: Dict[str, Any] = {
        "intent": intent,
        "slots": slots,
        "missing": missing,
        "sub_tasks": list(sub_tasks or []),
    }
    if route_transition:
        out["route_transition"] = route_transition
    return out


def should_bypass_write_guard(route: Dict[str, Any]) -> bool:
    """槽位续接或已齐 → 跳过首轮语境校验。"""
    intent = route.get("intent") or ""
    params = route.get("slots") or {}
    missing = route.get("missing") or []
    if is_slot_fill_continuation(
        intent, params, missing, sub_tasks=route.get("sub_tasks")
    ):
        return True
    if is_write_tool(intent) and is_ready(intent, params):
        return True
    return False


def is_ready(intent: str, params: Dict[str, Any]) -> bool:
    """判断参数是否已齐（可执行）。"""
    from services.intent.handlers import get_handler

    handler = get_handler(intent)
    if handler:
        return handler.is_ready(params)
    return False


def recover_write_tool_anchor(
    route: Dict[str, Any],
    *,
    pending: Optional[Dict[str, Any]] = None,
    history: Optional[List[dict]] = None,
) -> str:
    """route 字典版（tool_route_guard / classifier 兼容）。"""
    from services.intent.handlers import get_handler

    intent = route.get("intent") or ""
    params = route.get("slots") or {}
    handler = get_handler(intent)
    if handler:
        return handler.recover_anchor(params=params, pending=pending, history=history)
    return ""


def is_write_tool_ready(route: Dict[str, Any]) -> bool:
    """判断写操作工具是否就绪。"""
    intent = route.get("intent") or ""
    params = route.get("slots") or {}
    return is_write_tool(intent) and is_ready(intent, params)


def resolve_guard_context(
    query: str,
    route: Dict[str, Any],
    *,
    pending: Optional[Dict[str, Any]] = None,
    history: Optional[List[dict]] = None,
    explicit_context: Optional[str] = None,
) -> str:
    """解析闸门上下文。"""
    if explicit_context and explicit_context.strip():
        return explicit_context.strip()
    anchor = recover_write_tool_anchor(
        route,
        pending=pending,
        history=history,
    )
    if anchor:
        return anchor
    return (query or "").strip()
