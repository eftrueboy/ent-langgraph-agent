# -*- coding: utf-8 -*-
"""
意图分类数据模型

【架构说明】
- 本文件是统一入口：所有代码应从 `services.intent.models` 导入，
  不再直接导入 `models_contract`。
- 底层实现基于 `models_contract.py`（Pydantic 2.x，提供字段校验）。
- 向后兼容：通过属性别名（params / missing_fields）保持
  旧代码（dataclass 时代）继续工作。

【统一命名】
- slots: 统一槽位（替代旧 params）
- missing: 缺失字段（替代旧 missing_fields）
- resolved_by: 解析来源 (rules/embedding/llm/pending)
"""

from __future__ import annotations

# 底层实现 — 单一真相来源
from services.intent.models_contract import (
    IntentResult,
    IntentUnderstanding,
    AgentAction,
    SubTask,
    RuleScore,
    QueryType,
    ConfidenceLevel,
    ActionType,
    ResolvedBy,
)

__all__ = [
    # 核心模型
    "IntentResult",
    "IntentUnderstanding",
    "AgentAction",
    # 辅助模型
    "SubTask",
    "RuleScore",
    # 枚举
    "QueryType",
    "ConfidenceLevel",
    "ActionType",
    "ResolvedBy",
]
