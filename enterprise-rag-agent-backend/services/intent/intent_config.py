# -*- coding: utf-8 -*-
"""
意图服务全局配置常量

【设计原则】
- 所有魔法数字、阈值、路由映射统一在此文件中定义
- 各业务模块应从本文件导入，而非重复定义
- 业务方可调整参数而无需修改业务逻辑代码

【配置层次】
- 第 1 层（最高优先）：环境变量（.env）
- 第 2 层：YAML 校准文件（embedding_config.py 的 get_thresholds）
- 第 3 层：本文件中的硬编码默认值

【.env 覆盖说明】
- 运行时阈值可通过 .env 覆盖（如 GAP_THRESHOLD_HIGH=2.5）
- calibrate_embedding.py 校准结果写入 YAML，运行时 YAML 覆盖默认值
- .env 覆盖优先级最高（适合生产环境紧急调参）
- YAML 适合半自动校准后的持久化配置

【命名规范】
- 阈值: *_THRESHOLD_* / *_MIN_SCORE / *_MAX_BONUS
- 置信度: *_CONFIDENCE
- 系数: *_COEFFICIENT / *_WEIGHT
- 工具映射: INTENT_TO_TOOL
"""

from __future__ import annotations

# -------------------------------------------------------------------------
# .env 运行时覆盖支持（仅影响可调参数，映射常量不受影响）
# -------------------------------------------------------------------------
try:
    import os

    def _env_float(name: str, default: float) -> float:
        raw = os.getenv(name)
        if raw is None:
            return default
        try:
            return float(raw)
        except (ValueError, TypeError):
            return default

    def _env_int(name: str, default: int) -> int:
        raw = os.getenv(name)
        if raw is None:
            return default
        try:
            return int(raw)
        except (ValueError, TypeError):
            return default

except ImportError:
    def _env_float(_name: str, default: float) -> float:
        return default
    def _env_int(_name: str, default: int) -> int:
        return default


# =========================================================================
# 1. 置信度阈值（支持 .env 覆盖）
# =========================================================================

# Gap（最高分与次高分的差距）阈值，用于判断置信度等级
# gap >= GAP_THRESHOLD_HIGH → HIGH（规则直接路由）
# gap >= GAP_THRESHOLD_MEDIUM → MEDIUM（需 Embedding 辅助）
GAP_THRESHOLD_HIGH: float = _env_float("GAP_THRESHOLD_HIGH", 3.0)
GAP_THRESHOLD_MEDIUM: float = _env_float("GAP_THRESHOLD_MEDIUM", 1.0)

# 最低分数阈值：所有类型得分均低于此值时判定为 LOW
MIN_SCORE_THRESHOLD: float = _env_float("MIN_SCORE_THRESHOLD", 1.0)


# =========================================================================
# 2. 置信度计算公式参数（支持 .env 覆盖）
# =========================================================================

# 强置信度（最高分 >= HIGH_SCORE_MIN / 唯一类型命中）
HIGH_SCORE_MIN: float = _env_float("HIGH_SCORE_MIN", 6.0)
STRONG_HIGH_CONFIDENCE: float = _env_float("STRONG_HIGH_CONFIDENCE", 0.9)
SINGLE_MATCH_CONFIDENCE: float = _env_float("SINGLE_MATCH_CONFIDENCE", 0.85)

# 高 Gap 区间：gap >= GAP_THRESHOLD_HIGH
HIGH_GAP_BASE: float = _env_float("HIGH_GAP_BASE", 0.7)
HIGH_GAP_MAX_BONUS: float = _env_float("HIGH_GAP_MAX_BONUS", 0.2)
HIGH_GAP_COEFFICIENT: float = _env_float("HIGH_GAP_COEFFICIENT", 0.05)

# 中 Gap 区间：gap >= GAP_THRESHOLD_MEDIUM 且 < GAP_THRESHOLD_HIGH
MEDIUM_GAP_BASE: float = _env_float("MEDIUM_GAP_BASE", 0.4)
MEDIUM_GAP_COEFFICIENT: float = _env_float("MEDIUM_GAP_COEFFICIENT", 0.15)

# 低置信度归一化因子
LOW_CONFIDENCE_NORMALIZER: float = _env_float("LOW_CONFIDENCE_NORMALIZER", 3.0)


# =========================================================================
# 3. 关键词匹配分数（运行时可覆盖）
# =========================================================================

KEYWORD_SCORE: float = _env_float("KEYWORD_SCORE", 3.0)
PATTERN_SCORE: float = _env_float("PATTERN_SCORE", 5.0)
NAME_SCORE: float = _env_float("NAME_SCORE", 2.0)
KNOWLEDGE_OBJECT_WEIGHT: float = _env_float("KNOWLEDGE_OBJECT_WEIGHT", 0.5)


# =========================================================================
# 4. 各来源置信度默认值
# =========================================================================

# Pending FSM 多轮补全完成后的置信度
PENDING_COMPLETE_CONFIDENCE: float = _env_float("PENDING_COMPLETE_CONFIDENCE", 0.85)

# LLM 仲裁后的置信度
LLM_ARBITRATION_CONFIDENCE: float = _env_float("LLM_ARBITRATION_CONFIDENCE", 0.75)

# Type rules 低置信度规则
TYPE_RULE_LOW_CONFIDENCE: float = _env_float("TYPE_RULE_LOW_CONFIDENCE", 0.15)


# =========================================================================
# 5. Embedding 相似度阈值（支持 .env + YAML 双层覆盖）
# =========================================================================
# 优先级：.env > YAML（由 calibrate_embedding.py 写入）> 本文件默认值

EMBED_SIM_THRESHOLD: float = _env_float("EMBED_SIM_THRESHOLD", 0.42)
EMBED_SIM_MARGIN: float = _env_float("EMBED_SIM_MARGIN", 0.06)
LEAVE_SUBMIT_MIN_SCORE: float = _env_float("LEAVE_SUBMIT_MIN_SCORE", 0.65)

# embedding_config.py 的 get_thresholds() 仍从 YAML 动态读取，覆盖上述默认值
# calibrate_embedding.py 校准后写回 YAML，YAML 持久化覆盖


# =========================================================================
# 6. 意图 → 工具名路由映射（静态常量，不受 .env 影响）
# =========================================================================

INTENT_TO_TOOL: dict[str, str] = {
    "attendance": "query_attendance",
    "salary": "query_salary",
    "department": "query_employee_info",
    "leave_status": "get_approval_status",
    "leave_balance": "query_leave_balance",
    "leave_apply": "submit_leave_approval",
    # 工具名直接作为 primary_intent（透传）
    "submit_leave_approval": "submit_leave_approval",
    "query_leave_balance": "query_leave_balance",
    "query_attendance": "query_attendance",
    "query_salary": "query_salary",
    "query_employee_info": "query_employee_info",
    "get_approval_status": "get_approval_status",
}


# =========================================================================
# 7. 工具名常量（静态常量，不受 .env 影响）
# =========================================================================

TOOL_QUERY_ATTENDANCE = "query_attendance"
TOOL_QUERY_SALARY = "query_salary"
TOOL_QUERY_EMPLOYEE_INFO = "query_employee_info"
TOOL_GET_APPROVAL_STATUS = "get_approval_status"
TOOL_QUERY_LEAVE_BALANCE = "query_leave_balance"
TOOL_SUBMIT_LEAVE_APPROVAL = "submit_leave_approval"
TOOL_SUBMIT_REIMBURSEMENT = "submit_reimbursement"
TOOL_SUBMIT_LEAVE = "submit_leave_approval"        # 别名（兼容旧代码）
TOOL_SUBMIT_REIMBURSE = "submit_reimbursement"     # 别名（兼容旧代码）

# 需要姓名的工具
TOOLS_NEED_PERSON_NAME: frozenset[str] = frozenset({
    TOOL_QUERY_ATTENDANCE,
    TOOL_QUERY_SALARY,
    TOOL_QUERY_EMPLOYEE_INFO,
    TOOL_GET_APPROVAL_STATUS,
    TOOL_QUERY_LEAVE_BALANCE,
    TOOL_SUBMIT_LEAVE_APPROVAL,
    TOOL_SUBMIT_REIMBURSEMENT,
})

# 复合意图标识符（用于 base_handler.py COMPOSITE_ROUTE_INTENTS）
COMPOSITE_INTENTS: frozenset[str] = frozenset({
    "HYBRID",
    "MULTI_TOOL",
    "DEPENDENT_TASKS",
})
