# -*- coding: utf-8 -*-
"""
置信度计算模块

【功能】
1. 计算各意图类型的规则得分
2. 计算置信度
3. 确定置信度等级

【阈值设计】
- HIGH: gap >= 3，规则直接路由
- MEDIUM: 1 <= gap < 3，需 Embedding 辅助
- LOW: gap < 1，需 LLM 仲裁
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Optional

from .intent_config import (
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
)
from .models import ConfidenceLevel, RuleScore


# ==================== 置信度计算 ====================

def calculate_confidence(
    rag_score: float,
    tool_score: float,
    action_score: float,
) -> Tuple[float, ConfidenceLevel, RuleScore]:
    """
    计算置信度

    【阈值设计】
    - HIGH: gap >= 3，规则直接路由
    - MEDIUM: 1 <= gap < 3，需 Embedding 辅助
    - LOW: gap < 1，需 LLM 仲裁

    【特殊规则】
    - 如果只有一个类型得分 > 0，其他为 0 → HIGH
    - 如果最高得分 >= HIGH_SCORE_MIN → HIGH

    Args:
        rag_score: RAG 查询得分
        tool_score: 工具查询得分
        action_score: 工具操作得分

    Returns:
        (confidence, level, rule_score)
    """
    max_score = max(rag_score, tool_score, action_score)
    scores = [rag_score, tool_score, action_score]
    scores_sorted = sorted(scores, reverse=True)

    # 计算 gap
    if len(scores_sorted) >= 2:
        gap = scores_sorted[0] - scores_sorted[1]
    else:
        gap = max_score

    rule_score = RuleScore(
        rag_score=rag_score,
        tool_score=tool_score,
        action_score=action_score,
        gap=gap,
        max_score=max_score,
    )

    # 计数非零分数
    non_zero_scores = [s for s in scores if s > 0]

    # 计算置信度
    if max_score < MIN_SCORE_THRESHOLD:
        # 分数太低
        confidence = 0.0
        level = ConfidenceLevel.LOW
    elif max_score >= HIGH_SCORE_MIN:
        # 最高分很高 → HIGH
        confidence = STRONG_HIGH_CONFIDENCE
        level = ConfidenceLevel.HIGH
    elif len(non_zero_scores) == 1:
        # 只有一个类型得分 → HIGH（明确意图）
        confidence = SINGLE_MATCH_CONFIDENCE
        level = ConfidenceLevel.HIGH
    elif gap >= GAP_THRESHOLD_HIGH:
        # 高置信度：差距足够大
        confidence = HIGH_GAP_BASE + min(
            HIGH_GAP_MAX_BONUS,
            (gap - GAP_THRESHOLD_HIGH) * HIGH_GAP_COEFFICIENT,
        )
        level = ConfidenceLevel.HIGH
    elif gap >= GAP_THRESHOLD_MEDIUM:
        # 中置信度：有一定差距
        confidence = MEDIUM_GAP_BASE + (gap - GAP_THRESHOLD_MEDIUM) * MEDIUM_GAP_COEFFICIENT
        level = ConfidenceLevel.MEDIUM
    else:
        # 低置信度：差距太小
        confidence = max_score / (max_score + LOW_CONFIDENCE_NORMALIZER) if max_score > 0 else 0.0
        level = ConfidenceLevel.LOW

    return confidence, level, rule_score


# ==================== 关键词匹配得分 ====================

def calculate_scores(query: str) -> Tuple[float, float, float, List[str]]:
    """
    计算各意图类型的得分

    Args:
        query: 用户查询

    Returns:
        (rag_score, tool_score, action_score, matched_keywords)
    """
    from .rules_config import (
        STRONG_RAG_PHRASES,
        STRONG_RAG_REGEXES,
        STRONG_TOOL_PHRASES,
        RAG_PHRASES,
        KNOWLEDGE_OBJECTS,
        TOOL_KEYWORDS,
        ACTION_KEYWORDS,
        match_strong_rag_phrase,
        match_strong_tool_phrase,
    )

    rag_score = 0.0
    tool_score = 0.0
    action_score = 0.0
    matched_keywords = []

    # 1. 强 Phrase（最高权重，表达用户目标）
    strong_rag = match_strong_rag_phrase(query)
    if strong_rag:
        rag_score += PATTERN_SCORE
        matched_keywords.append(f"STRONG_RAG:{strong_rag}")

    strong_tool = match_strong_tool_phrase(query)
    if strong_tool:
        action_score += PATTERN_SCORE
        matched_keywords.append(f"STRONG_TOOL:{strong_tool}")

    # 2. 补充 RAG 得分（强 Phrase 已命中时不重复计 ACTION 弱词）
    for phrase in RAG_PHRASES:
        if phrase in query and f"RAG:{phrase}" not in str(matched_keywords):
            rag_score += KEYWORD_SCORE
            matched_keywords.append(f"RAG:{phrase}")

    for obj in KNOWLEDGE_OBJECTS:
        if obj in query:
            rag_score += KEYWORD_SCORE * KNOWLEDGE_OBJECT_WEIGHT
            matched_keywords.append(f"RAG:{obj}")

    # 3. Tool 得分
    for kw_list in TOOL_KEYWORDS.values():
        for kw in kw_list:
            if kw in query:
                tool_score += KEYWORD_SCORE
                matched_keywords.append(f"TOOL:{kw}")

    # 4. 弱 Action 得分（强 RAG 已命中时不计，避免「我想请假+流程」拉低 gap）
    if not strong_rag:
        for kw in ACTION_KEYWORDS:
            if kw in query:
                action_score += KEYWORD_SCORE
                matched_keywords.append(f"ACTION:{kw}")

    return rag_score, tool_score, action_score, matched_keywords
