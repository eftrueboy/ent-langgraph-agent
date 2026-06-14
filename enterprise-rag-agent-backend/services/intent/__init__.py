# -*- coding: utf-8 -*-
"""
意图分类模块

【使用方式】
from services.intent import classify_intent, QueryType, IntentResult, ConfidenceLevel

【目录结构（Phase 2 重构后）】
- models.py / models_v2.py: 数据模型
- models_contract.py: 统一合约模型（Pydantic）
- classifier_entry.py: 核心分类入口
- classifier/rule_based.py: 规则分类核心
- confidence.py: 置信度计算
- confidence_routing.py: 置信度路由
- classifier_pending.py: 多轮 pending 续接
- splitter.py: Query 拆分
- dependency.py: 依赖分析
- dag.py: DAG 构建与执行
- rules_config/: 规则配置
- handlers/: 写操作处理器（Handler 模式）
- config/: YAML 配置驱动
- engine.py: IntentEngine 统一门面
"""
from __future__ import annotations

# 顶层导入（避免相对 import 循环问题）
# 所有内部模块使用绝对路径从 services.intent.* 导入
from services.intent.models import (
    QueryType,
    ConfidenceLevel,
    SubTask,
    IntentResult,
    IntentUnderstanding,
    RuleScore,
)
from services.intent.intent_config import (
    GAP_THRESHOLD_HIGH,
    GAP_THRESHOLD_MEDIUM,
    MIN_SCORE_THRESHOLD,
    KEYWORD_SCORE,
    PATTERN_SCORE,
    NAME_SCORE,
    HIGH_SCORE_MIN,
    STRONG_HIGH_CONFIDENCE,
    SINGLE_MATCH_CONFIDENCE,
    HIGH_GAP_BASE,
    HIGH_GAP_MAX_BONUS,
    HIGH_GAP_COEFFICIENT,
    MEDIUM_GAP_BASE,
    MEDIUM_GAP_COEFFICIENT,
    LOW_CONFIDENCE_NORMALIZER,
    KNOWLEDGE_OBJECT_WEIGHT,
    PENDING_COMPLETE_CONFIDENCE,
    LLM_ARBITRATION_CONFIDENCE,
    TYPE_RULE_LOW_CONFIDENCE,
    EMBED_SIM_THRESHOLD,
    EMBED_SIM_MARGIN,
    LEAVE_SUBMIT_MIN_SCORE,
    INTENT_TO_TOOL,
    TOOLS_NEED_PERSON_NAME,
    COMPOSITE_INTENTS,
)
from services.intent.classifier_entry import classify_intent, extract_name
from services.intent.confidence_routing import apply_confidence_routing
from services.intent.splitter import split_query
from services.intent.dependency import (
    analyze_dependencies,
    has_dependencies,
    get_execution_order,
    build_task_dag,
    get_execution_plan,
)
from services.intent.dag import DAG, DAGNode, TaskStatus, build_dag

# IntentEngine 统一门面（新增）
from services.intent.engine import (
    IntentEngine,
    get_intent_engine,
    process_intent,
    classify_intent_fast,
)

# 规则配置化（新增）
from services.intent.config import (
    RuleLoader,
    get_rule_loader,
    load_rules_from_yaml,
)

# Handler 模式（新增，放在最后避免循环导入）
from services.intent.handlers import (
    BaseToolHandler,
    HANDLER_REGISTRY,
    get_handler,
    get_write_handlers,
    is_write_tool,
)
from services.intent.handlers import (
    TOOL_SUBMIT_LEAVE,
    TOOL_SUBMIT_REIMBURSE,
)

__all__ = [
    # 主入口
    "classify_intent",
    "apply_confidence_routing",

    # 数据模型
    "QueryType",
    "ConfidenceLevel",
    "SubTask",
    "IntentResult",
    "IntentUnderstanding",
    "RuleScore",

    # 置信度阈值与公式参数
    "GAP_THRESHOLD_HIGH",
    "GAP_THRESHOLD_MEDIUM",
    "MIN_SCORE_THRESHOLD",
    "KEYWORD_SCORE",
    "PATTERN_SCORE",
    "NAME_SCORE",
    "HIGH_SCORE_MIN",
    "STRONG_HIGH_CONFIDENCE",
    "SINGLE_MATCH_CONFIDENCE",
    "HIGH_GAP_BASE",
    "HIGH_GAP_MAX_BONUS",
    "HIGH_GAP_COEFFICIENT",
    "MEDIUM_GAP_BASE",
    "MEDIUM_GAP_COEFFICIENT",
    "LOW_CONFIDENCE_NORMALIZER",
    "KNOWLEDGE_OBJECT_WEIGHT",
    "PENDING_COMPLETE_CONFIDENCE",
    "LLM_ARBITRATION_CONFIDENCE",
    "TYPE_RULE_LOW_CONFIDENCE",
    "EMBED_SIM_THRESHOLD",
    "EMBED_SIM_MARGIN",
    "LEAVE_SUBMIT_MIN_SCORE",

    # 路由配置
    "INTENT_TO_TOOL",
    "TOOLS_NEED_PERSON_NAME",
    "COMPOSITE_INTENTS",

    # 辅助函数
    "extract_name",
    "split_query",

    # 依赖分析
    "analyze_dependencies",
    "has_dependencies",
    "get_execution_order",
    "build_task_dag",
    "get_execution_plan",

    # DAG
    "DAG",
    "DAGNode",
    "TaskStatus",
    "build_dag",

    # IntentEngine 门面（新增）
    "IntentEngine",
    "get_intent_engine",
    "process_intent",
    "classify_intent_fast",

    # 规则配置化（新增）
    "RuleLoader",
    "get_rule_loader",
    "load_rules_from_yaml",

    # Handler 模式（新增）
    "BaseToolHandler",
    "HANDLER_REGISTRY",
    "get_handler",
    "get_write_handlers",
    "is_write_tool",
    "TOOL_SUBMIT_LEAVE",
    "TOOL_SUBMIT_REIMBURSE",
]
