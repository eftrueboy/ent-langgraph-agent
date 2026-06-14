# -*- coding: utf-8 -*-
"""
Shim 层：Phase 2 迁移期间，原 import 路径仍可访问。

原文件 `classify_core.py` → 已迁移到 `classifier/rule_based.py`。
所有原有导出保持不变，由本 shim 提供向后兼容。
"""
from services.intent.classifier.rule_based import (
    classify_intent,
    classify_single,
    classify_multi,
    determine_type,
    _classify_effective_query,
)

# 原模块的导出（兼容旧 import）
from services.intent.classifier.rule_based import (
    TOOL_NAME_MAP,
    NAME_STOPWORDS,
    attendance_missing_fields,
    enrich_attendance_params,
    extract_date,
    extract_name,
    _low_confidence_result,
)
