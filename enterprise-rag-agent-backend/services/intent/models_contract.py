# -*- coding: utf-8 -*-
"""
意图模块核心数据模型合约（统一版本）。

【设计目标】
- 所有模块基于此模型进行输入输出，彻底消灭字典传参
- 使用 Pydantic 2.x 提供字段校验 + IDE 自动补全

【命名统一】
- slots: 统一槽位（替代旧 params）
- missing: 缺失字段（替代旧 missing_fields）
- resolved_by: 解析来源 (rules/embedding/llm/pending)
"""
from __future__ import annotations

from pydantic import BaseModel, Field, ConfigDict, model_validator
from typing import Any, Dict, List, Optional
from enum import Enum


# ---------------------------------------------------------------------------
# 枚举定义
# ---------------------------------------------------------------------------

class QueryType(str, Enum):
    """问题类型枚举（str + Enum mixin，JSON 序列化一致）。"""
    RAG_QUERY = "rag_query"
    TOOL_QUERY = "tool_query"
    TOOL_ACTION = "tool_action"
    DEPENDENT_TASKS = "dependent_tasks"
    HYBRID = "hybrid"
    MULTI_TOOL = "multi_tool"
    LOW_CONFIDENCE = "low_confidence"

    @classmethod
    def from_string(cls, value: str) -> "QueryType":
        try:
            return cls(value)
        except ValueError:
            return cls.RAG_QUERY


class ConfidenceLevel(str, Enum):
    """置信度等级（与 confidence_routing.py 中的阈值设计一致）。"""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

    @classmethod
    def from_string(cls, value: str) -> "ConfidenceLevel":
        try:
            return cls(value)
        except ValueError:
            return cls.HIGH


class ActionType(str, Enum):
    """Agent 执行动作类型。"""
    CALL_TOOL = "CALL_TOOL"
    ASK_USER = "ASK_USER"
    SEARCH = "SEARCH"
    MULTI = "MULTI"
    HYBRID = "HYBRID"


class ResolvedBy(str, Enum):
    """意图解析来源。"""
    RULES = "rules"
    EMBEDDING = "embedding"
    LLM = "llm"
    PENDING = "pending"
    CONTEXTUAL = "contextual"
    CLARIFY = "clarify"


# ---------------------------------------------------------------------------
# 辅助模型
# ---------------------------------------------------------------------------

class SubTask(BaseModel):
    """子任务结构。"""
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    task_id: str = ""
    query: str = ""
    route: str = ""
    tool_name: Optional[str] = None
    params: Dict[str, Any] = Field(default_factory=dict)
    depends_on: List[str] = Field(default_factory=list)
    output_var: Optional[str] = None


class RuleScore(BaseModel):
    """规则得分详情（调试用）。"""
    model_config = ConfigDict(from_attributes=True)

    rag_score: float = 0.0
    tool_score: float = 0.0
    action_score: float = 0.0
    gap: float = 0.0
    max_score: float = 0.0
    matched_keywords: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 核心意图结果模型
# ---------------------------------------------------------------------------

class IntentResult(BaseModel):
    """
    意图识别结果（统一合约）。

    所有模块（Classifier、Router、Planner、Handler）都基于此模型交互。
    """
    model_config = ConfigDict(
        from_attributes=True,
        populate_by_name=True,
        extra="allow",
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_legacy_fields(cls, data: Any) -> Any:
        """初始化时把旧字段 params/missing_fields 归一化到标准字段。"""
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        if "slots" not in normalized and "params" in normalized:
            normalized["slots"] = normalized["params"]
        if "missing" not in normalized and "missing_fields" in normalized:
            normalized["missing"] = normalized["missing_fields"]
        return normalized

    # 核心分类
    query_type: QueryType = QueryType.RAG_QUERY
    primary_intent: Optional[str] = None

    # 统一槽位（替代旧 params）
    slots: Dict[str, Any] = Field(default_factory=dict)

    # 缺失字段（替代旧 missing_fields）
    missing: List[str] = Field(default_factory=list)

    # 推理过程
    reasoning: List[str] = Field(default_factory=list)

    # 子任务分解
    sub_tasks: List[SubTask] = Field(default_factory=list)

    # 置信度
    confidence: float = 1.0
    confidence_level: ConfidenceLevel = ConfidenceLevel.HIGH
    rule_scores: RuleScore = Field(default_factory=RuleScore)

    # 解析来源
    resolved_by: ResolvedBy = ResolvedBy.RULES

    # 路由元数据
    dialogue_resolved_by: Optional[str] = None
    route_source: Optional[str] = None
    route_transition: Optional[str] = None
    matched_type_rule: Optional[str] = None

    # 执行顺序（HYBRID 专用：tool_first | rag_first）
    execution_order: Optional[str] = None

    # ---- 方法 ----

    def needs_escalation(self) -> bool:
        """是否需要 LLM 仲裁（LOW 置信度）。"""
        return self.confidence_level == ConfidenceLevel.LOW

    def needs_embedding_fallback(self) -> bool:
        """是否需要 Embedding 辅助（MEDIUM 置信度）。"""
        return self.confidence_level == ConfidenceLevel.MEDIUM

    def is_confident(self) -> bool:
        """是否高置信（HIGH 置信度）。"""
        return self.confidence_level == ConfidenceLevel.HIGH

    def to_understanding(
        self, conf_meta: Optional[Dict[str, Any]] = None
    ) -> "IntentUnderstanding":
        """转换为 Intent 层对外合约。"""
        return IntentUnderstanding.from_intent_result(self, conf_meta or {})

    def model_dump(self, **kwargs) -> Dict[str, Any]:
        """序列化时仅输出标准字段 slots/missing。"""
        data = super().model_dump(**kwargs)
        data["slots"] = data.pop("slots", {})
        data["missing"] = data.pop("missing", [])
        return data


# ---------------------------------------------------------------------------
# IntentUnderstanding（Phase 2 对外合约）
# ---------------------------------------------------------------------------

class IntentUnderstanding(BaseModel):
    """
    Intent 层对外合约（Phase 2）。

    公共字段：primary_intent、slots、missing。
    hints 承载 query_type、置信度、复合句 classified_sub_tasks 等（Planner 还原用）。
    """
    model_config = ConfigDict(from_attributes=True)

    primary_intent: Optional[str] = None
    slots: Dict[str, Any] = Field(default_factory=dict)
    missing: List[str] = Field(default_factory=list)
    hints: Dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_intent_result(
        cls,
        intent_result: IntentResult,
        conf_meta: Optional[Dict[str, Any]] = None,
    ) -> "IntentUnderstanding":
        meta = dict(conf_meta or {})
        reasoning = list(intent_result.reasoning or [])
        classified_sub_tasks = [
            {
                "task_id": st.task_id,
                "query": st.query,
                "route": st.route,
                "tool_name": st.tool_name,
                "params": dict(st.params or {}),
                "depends_on": list(st.depends_on or []),
                "output_var": st.output_var,
            }
            for st in (intent_result.sub_tasks or [])
        ]

        query_type_val = intent_result.query_type
        if hasattr(query_type_val, "value"):
            query_type_str = query_type_val.value
        else:
            query_type_str = str(query_type_val)

        conf_level_val = intent_result.confidence_level
        if hasattr(conf_level_val, "value"):
            conf_level_str = conf_level_val.value
        else:
            conf_level_str = str(conf_level_val)

        hints: Dict[str, Any] = {
            "query_type": query_type_str,
            "confidence": meta.get("confidence", intent_result.confidence),
            "confidence_level": meta.get("confidence_level", conf_level_str),
            "confidence_resolved_by": meta.get(
                "confidence_resolved_by",
                (
                    intent_result.resolved_by.value
                    if hasattr(intent_result.resolved_by, "value")
                    else str(intent_result.resolved_by)
                ),
            ),
            "reasoning_lines": reasoning,
            "classified_sub_tasks": classified_sub_tasks,
            "dialogue_resolved_by": intent_result.dialogue_resolved_by,
            "route_source": intent_result.route_source,
            "route_transition": intent_result.route_transition,
            "matched_type_rule": intent_result.matched_type_rule,
        }
        dc = meta.get("degraded_code")
        if dc:
            hints["degraded_code"] = dc
        return cls(
            primary_intent=intent_result.primary_intent,
            slots=dict(intent_result.slots or {}),
            missing=list(intent_result.missing or []),
            hints=hints,
        )

    @classmethod
    def from_state_dict(cls, raw: Dict[str, Any]) -> "IntentUnderstanding":
        if not raw:
            return cls()
        return cls(
            primary_intent=raw.get("primary_intent"),
            slots=dict(raw.get("slots") or raw.get("params") or {}),
            missing=list(raw.get("missing") or raw.get("missing_fields") or []),
            hints=dict(raw.get("hints") or {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "primary_intent": self.primary_intent,
            "slots": dict(self.slots or {}),
            "missing": list(self.missing or []),
            "hints": dict(self.hints or {}),
        }

    def to_intent_result(self) -> IntentResult:
        """Planner / slot_filling 内部还原完整 IntentResult。"""
        h = self.hints or {}
        sub_tasks = [
            SubTask(
                task_id=st.get("task_id") or "",
                query=st.get("query") or "",
                route=st.get("route") or "",
                tool_name=st.get("tool_name"),
                params=dict(st.get("params") or {}),
                depends_on=list(st.get("depends_on") or []),
                output_var=st.get("output_var"),
            )
            for st in h.get("classified_sub_tasks") or []
        ]
        reasoning = list(h.get("reasoning_lines") or [])
        qt = h.get("query_type") or "rag_query"
        cl = h.get("confidence_level") or "high"
        rb = h.get("confidence_resolved_by") or "rules"

        qt_val = QueryType.from_string(qt) if isinstance(qt, str) else qt
        cl_val = ConfidenceLevel.from_string(cl) if isinstance(cl, str) else cl

        # 防御：截断旧格式遗留的复合值（如 "rules:contextual_fill" → "rules"）
        if isinstance(rb, str) and ":" in rb:
            rb = rb.split(":")[0]
        try:
            rb_val = ResolvedBy(rb) if isinstance(rb, str) else rb
        except ValueError:
            rb_val = ResolvedBy.RULES

        return IntentResult(
            query_type=qt_val,
            primary_intent=self.primary_intent,
            slots=dict(self.slots or {}),
            missing=list(self.missing or []),
            reasoning=reasoning,
            sub_tasks=sub_tasks,
            confidence=float(h.get("confidence") or 1.0),
            confidence_level=cl_val,
            rule_scores=RuleScore(),
            resolved_by=rb_val,
            dialogue_resolved_by=h.get("dialogue_resolved_by"),
            route_source=h.get("route_source"),
            route_transition=h.get("route_transition"),
            matched_type_rule=h.get("matched_type_rule"),
        )


# ---------------------------------------------------------------------------
# Agent Action 模型
# ---------------------------------------------------------------------------

class AgentAction(BaseModel):
    """
    Agent 执行动作（统一合约）。

    所有下游（LangGraph 节点、工具调用）基于此模型交互。
    """
    model_config = ConfigDict(from_attributes=True)

    action: ActionType
    thought: str = ""
    params: Dict[str, Any] = Field(default_factory=dict)
    missing: List[str] = Field(default_factory=list)
    sub_tasks: List[Dict[str, Any]] = Field(default_factory=list)
    intent: Optional[str] = None
    execution_mode: Optional[str] = None
    pending_intent: Optional[str] = None
    pending_params: Optional[Dict[str, Any]] = None
    pending_missing: Optional[List[str]] = None
