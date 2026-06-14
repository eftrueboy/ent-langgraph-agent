# -*- coding: utf-8 -*-
"""
Shim 层：原 import 路径仍可访问。

实际代码位置：
- `classify_intent` + `_classify_effective_query`: `services/intent/classifier_entry.py`
- `classify_single/multi` 等: `services/intent/classifier/rule_based.py`
- `type_rules` 等: `services/intent/`（原地）
"""
from services.intent.classifier_entry import (
    classify_intent,
    _classify_effective_query,
    extract_name,
    advance_pending,
    resolve_before_classify,
    resolve_contextual_name_reply,
    resolve_pending_intent,
    resolve_pending_leave_submit,
    resolve_pending_reimburse_submit,
)
from services.intent.classifier.rule_based import (
    classify_single,
    classify_multi,
    determine_type,
    TOOL_NAME_MAP,
    NAME_STOPWORDS,
    attendance_missing_fields,
    enrich_attendance_params,
    extract_date,
    _low_confidence_result,
)
