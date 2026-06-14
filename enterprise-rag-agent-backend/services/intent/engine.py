# -*- coding: utf-8 -*-
"""
意图引擎统一门面（Facade）。

【设计目标】
- 提供统一的入口，对外屏蔽内部复杂流程
- 整合 classify_intent + apply_confidence_routing + plan_route_and_action
- 返回结构化的 IntentResult 和 AgentAction

【使用方式】
```python
from services.intent.engine import IntentEngine

engine = IntentEngine()
result = engine.process(
    query="帮我请3天年假",
    session_id="session_123",
    history=history,
    pending=pending,
)
# result.intent_result - IntentResult
# result.action - AgentAction
```
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .models_contract import (
    IntentResult,
    IntentUnderstanding,
    AgentAction,
    ActionType,
    QueryType,
    ConfidenceLevel,
    ResolvedBy,
)
from .handlers import get_handler, HANDLER_REGISTRY, is_write_tool

# Action 常量
ASK_USER = "ASK_USER"
CALL_TOOL = "CALL_TOOL"
MULTI = "MULTI"
SEARCH = "SEARCH"


class IntentEngine:
    """
    意图引擎统一门面。

    整合意图分类、置信度路由、动作规划三大阶段。
    """

    def __init__(self):
        self._initialized = False

    def _ensure_init(self) -> None:
        """确保处理器已初始化。"""
        if not self._initialized:
            HANDLER_REGISTRY._init_handlers()
            self._initialized = True

    def process(
        self,
        query: str,
        session_id: str = "",
        history: Optional[List[dict]] = None,
        pending: Optional[Dict[str, Any]] = None,
        known_names: Optional[List[str]] = None,
        record_trace: bool = True,
    ) -> Tuple[IntentResult, AgentAction, Dict[str, Any]]:
        """
        完整意图处理流程。

        Args:
            query: 用户输入
            session_id: 会话 ID
            history: 对话历史
            pending: 待处理状态
            known_names: 已知名单
            record_trace: 是否记录追踪

        Returns:
            (IntentResult, AgentAction, conf_meta)
        """
        self._ensure_init()

        # Phase 1: 意图分类
        intent_result = self._classify(query, history, pending, known_names)

        # Phase 2: 置信度路由
        intent_result, conf_meta = self._route(intent_result, query, history)

        # Phase 3: 动作规划
        action = self._plan(intent_result, conf_meta, query, session_id, history, pending)

        return intent_result, action, conf_meta

    def _classify(
        self,
        query: str,
        history: Optional[List[dict]],
        pending: Optional[Dict[str, Any]],
        known_names: Optional[List[str]],
    ) -> IntentResult:
        """意图分类。"""
        from services.intent.classifier_entry import classify_intent

        result = classify_intent(
            query=query,
            known_names=known_names,
            history=history,
            pending=pending,
        )
        return result

    def _route(
        self,
        intent_result: IntentResult,
        query: str,
        history: Optional[List[dict]],
    ) -> Tuple[IntentResult, Dict[str, Any]]:
        """置信度路由。"""
        from services.intent.confidence_routing import apply_confidence_routing

        return apply_confidence_routing(intent_result, query, history)

    def _plan(
        self,
        intent_result: IntentResult,
        conf_meta: Dict[str, Any],
        query: str,
        session_id: str,
        history: Optional[List[dict]],
        pending: Optional[Dict[str, Any]],
    ) -> AgentAction:
        """动作规划。"""
        from services.planning.plan_from_intent import plan_from_intent

        plan_result = plan_from_intent(
            intent_result=intent_result,
            conf_meta=conf_meta,
            query=query,
            session_id=session_id,
            history=history,
            pending=pending,
        )
        return self._convert_to_action(plan_result)

    def _convert_to_action(self, plan_result: Dict[str, Any]) -> AgentAction:
        """将规划结果转换为 AgentAction。"""
        action_str = plan_result.get("action", SEARCH)

        try:
            action_type = ActionType(action_str)
        except ValueError:
            action_type = ActionType.SEARCH

        return AgentAction(
            action=action_type,
            thought=plan_result.get("thought", ""),
            params=plan_result.get("slots") or {},
            missing=list(plan_result.get("missing") or []),
            sub_tasks=plan_result.get("sub_tasks", []),
            intent=plan_result.get("intent"),
            execution_mode=plan_result.get("execution_mode"),
            pending_intent=plan_result.get("pending_intent"),
            pending_params=plan_result.get("pending_params"),
            pending_missing=plan_result.get("pending_missing"),
        )

    # ---- 便捷方法 ----

    def classify_only(
        self,
        query: str,
        history: Optional[List[dict]] = None,
        pending: Optional[Dict[str, Any]] = None,
        known_names: Optional[List[str]] = None,
    ) -> IntentResult:
        """
        仅做意图分类（不路由、不规划）。

        用于快速分类场景。
        """
        return self._classify(query, history, pending, known_names)

    def classify_and_route(
        self,
        query: str,
        history: Optional[List[dict]] = None,
        pending: Optional[Dict[str, Any]] = None,
        known_names: Optional[List[str]] = None,
    ) -> Tuple[IntentResult, Dict[str, Any]]:
        """
        意图分类 + 置信度路由（不规划）。

        用于需要中间结果的场景。
        """
        intent_result = self._classify(query, history, pending, known_names)
        return self._route(intent_result, query, history)

    # ---- Handler 集成方法 ----

    def get_handler_for_intent(self, intent: str):
        """根据意图获取对应的处理器。"""
        self._ensure_init()
        return get_handler(intent)

    def parse_slots_with_handler(
        self,
        intent: str,
        query: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """使用 Handler 解析槽位。"""
        handler = self.get_handler_for_intent(intent)
        if handler:
            return handler.parse_params(query, context)
        return {}

    def compute_missing_with_handler(
        self,
        intent: str,
        params: Dict[str, Any],
    ) -> List[str]:
        """使用 Handler 计算缺失槽位。"""
        handler = self.get_handler_for_intent(intent)
        if handler:
            return handler.missing_fields(params)
        return []

    def ask_clarification_with_handler(
        self,
        intent: str,
        missing: List[str],
    ) -> str:
        """使用 Handler 生成追问话术。"""
        handler = self.get_handler_for_intent(intent)
        if handler:
            return handler.clarification_question(missing)
        return "请补充更多信息。"

    def merge_slots_with_handler(
        self,
        intent: str,
        current: Dict[str, Any],
        query: str,
        history: Optional[List[dict]] = None,
    ) -> Dict[str, Any]:
        """使用 Handler 合并多轮回复中的槽位。"""
        handler = self.get_handler_for_intent(intent)
        if handler and hasattr(handler, "merge_slot_from_reply"):
            return handler.merge_slot_from_reply(current, query, history)
        return current

    def __repr__(self) -> str:
        return "<IntentEngine>"


# ---------------------------------------------------------------------------
# 全局实例
# ---------------------------------------------------------------------------

_intent_engine: Optional[IntentEngine] = None


def get_intent_engine() -> IntentEngine:
    """获取全局 IntentEngine 实例。"""
    global _intent_engine
    if _intent_engine is None:
        _intent_engine = IntentEngine()
    return _intent_engine


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------

def process_intent(
    query: str,
    session_id: str = "",
    history: Optional[List[dict]] = None,
    pending: Optional[Dict[str, Any]] = None,
    known_names: Optional[List[str]] = None,
) -> Tuple[IntentResult, AgentAction, Dict[str, Any]]:
    """
    处理意图（快捷函数）。

    等价于 get_intent_engine().process(...)
    """
    return get_intent_engine().process(
        query=query,
        session_id=session_id,
        history=history,
        pending=pending,
        known_names=known_names,
    )


def classify_intent_fast(
    query: str,
    history: Optional[List[dict]] = None,
    pending: Optional[Dict[str, Any]] = None,
    known_names: Optional[List[str]] = None,
) -> IntentResult:
    """
    快速意图分类（快捷函数）。

    仅做分类，不路由不规划。
    """
    return get_intent_engine().classify_only(query, history, pending, known_names)
