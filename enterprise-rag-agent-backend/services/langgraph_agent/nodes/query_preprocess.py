# -*- coding: utf-8 -*-
"""
Query Preprocessing 节点（意图分类前的查询预处理）。

【职责】
1. 对话上下文中的代词消解（他/她/它 → 最近提到的人名）
2. 轻量 Query Rewrite（整合对话历史的查询优化）

【与现有系统的关系】
- 原有 `rewrite_query` 节点（在 planner→search 路径上）保留，
  但增加"已预处理跳过"机制，避免重复调用 LLM。
- 本节点产出 `resolved_query`，下游 intent_classifier / planner / search 统一使用。

【设计原则】
- 代词消解优先用规则（零成本）
- Rewrite 失败不阻断主流程（catch → passthrough）
- 原始查询保留在 original_query 字段，供追溯
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from services.langgraph_agent.conversation_phase import ConversationPhase, with_phase
from services.langgraph_agent.state import AgentState

logger = logging.getLogger(__name__)

# 中文人称代词（系统只处理第三人称，避免误替换第一/二人称）
_PRONOUN_PATTERNS = [
    (re.compile(r"(?<!\w)他(?!的|们|自己)"), None),   # "他" 但非"他的/他们/他自己"
    (re.compile(r"(?<!\w)她(?!的|们|自己)"), None),
]

# 需要上下文才能消解的关键词模式
_CONTEXTUAL_TRIGGERS = re.compile(
    r"(他|她)(.{0,20}?(?:结婚|工资|休假|请假|年假|婚假|产假|病假|部门|职位|入职|离职|合同|社保|公积金|考勤|打卡|出差|报销|加班|调休|年假余额|假期余额))",
    re.IGNORECASE,
)


def _extract_last_person_from_history(history: List[dict]) -> Optional[str]:
    """
    从对话历史中提取最后一个被确认的人名。

    【策略】
    1. 优先从 history 中已经结构化存储的实体找
    2. 回退：从最后一条 user 和 assistant 消息中用 NER 提取
    3. 返回第一个找到的候选人
    """
    if not history:
        return None

    # 策略1：从历史结构化字段中找（如果历史里有 slots.employee_name 等）
    for msg in reversed(history):
        if isinstance(msg, dict):
            content = msg.get("content", "")
            # 简单启发式：消息中出现的最后一个两字或三字中文名
            # 这里不做完整 NER（避免重复调用），用轻量正则
            name_match = re.search(r"[\u4e00-\u9fa5]{2,4}(?=[的能可以会要吗])", content)
            if name_match:
                candidate = name_match.group().strip()
                # 排除常见非人名词
                if candidate not in ("什么时候", "什么地方", "什么部门", "多少天", "有没有", "是不是"):
                    return candidate
    return None


def _resolve_pronouns(query: str, history: List[dict]) -> str:
    """
    规则化代词消解。

    如果 query 中包含"他/她"且上下文中有可解析的人名，则替换。
    否则返回原 query。
    """
    if not history:
        return query

    last_person = _extract_last_person_from_history(history)
    if not last_person:
        return query

    # 检查 query 中是否真的有待消解代词
    if not re.search(r"(?<!\w)[他她](?!的|们|自己)", query):
        return query

    resolved = query
    for pattern, _ in _PRONOUN_PATTERNS:
        if pattern.search(resolved):
            resolved = pattern.sub(last_person, resolved)
            logger.info(
                "query_preprocess.pronoun_resolved",
                extra={"original": query, "resolved": resolved, "person": last_person},
            )
            break

    return resolved


async def _lightweight_rewrite(query: str, history: List[dict]) -> str:
    """
    轻量 Query Rewrite（仅在代词解析后或上下文断裂时调用）。

    复用现有 rag_service.rewrite_query，但：
    - 只处理"有实际歧义"的情况（含代词、省略主语等）
    - 失败时静默降级为原 query
    """
    try:
        from services.rag_service import rewrite_query, _compose_search_query
        rewritten = await rewrite_query(query, history)
        return _compose_search_query(query, rewritten)
    except Exception as exc:
        logger.warning(
            "query_preprocess.rewrite_skipped",
            extra={"error": str(exc)[:200]},
        )
        return query


def _needs_rewrite(query: str, history: List[dict]) -> bool:
    """
    判断 query 是否需要 rewrite。

    触发条件：
    - query 太短（<4字）且上下文不空 → 可能承前省略
    - query 含代词（他/她/它）→ 已由 _resolve_pronouns 处理，但 rewrite 可补全
    - query 含模糊指代（"这样"、"那种"等）
    """
    if not history:
        return False

    # 有代词 → 需要 rewrite 补全
    if re.search(r"[他她它]", query):
        return True

    # 过短 query + 有上下文 → 可能省略了主语
    if len(query.strip()) < 4 and len(history) > 0:
        return True

    return False


async def query_preprocess_node(state: AgentState) -> Dict[str, Any]:
    """
    LangGraph 节点：查询预处理。

    产出：
    - query: 解析后的查询（下游统一用这个）
    - original_query: 原始查询（保留用于追溯/日志）
    - resolved_query: 显式保留解析结果
    - preprocess_resolved: 是否发生了实际解析
    - preprocess_resolved_by: 解析方式（"none" | "pronoun" | "rewrite" | "both"）
    """
    query = state["query"]
    session_id = state["session_id"]

    from services.session_history import get_dialogue_history

    history = get_dialogue_history(session_id, state.get("history"))

    resolved = query
    resolved_by = "none"

    # Step 1: 代词消解
    if re.search(r"[他她它]", query) and history:
        resolved = _resolve_pronouns(query, history)
        if resolved != query:
            resolved_by = "pronoun"

    # Step 2: 轻量 rewrite（仅在需要时）
    # 【关键】pending 是写工具时，所有 query 都不 rewrite（由 pending_fsm 处理补槽）
    try:
        from services.dialogue_manager import dm_pending_raw
        from services.intent.handlers import is_pending_write_tool
        p = dm_pending_raw(session_id)
        if is_pending_write_tool(p):
            pass  # skip rewrite
        elif _needs_rewrite(resolved, history):
            rewritten = await _lightweight_rewrite(resolved, history)
            if rewritten != resolved:
                resolved_by = f"{resolved_by}+rewrite" if resolved_by != "none" else "rewrite"
                resolved = rewritten
    except Exception:
        if _needs_rewrite(resolved, history):
            rewritten = await _lightweight_rewrite(resolved, history)
            if rewritten != resolved:
                resolved_by = f"{resolved_by}+rewrite" if resolved_by != "none" else "rewrite"
                resolved = rewritten

    preprocess_resolved = resolved != query

    if preprocess_resolved:
        logger.info(
            "query_preprocess.resolved",
            extra={
                "session_id": session_id,
                "original": query[:100],
                "resolved": resolved[:100],
                "resolved_by": resolved_by,
            },
        )

    return with_phase(
        ConversationPhase.QUERY_PREPROCESSING,
        {
            "original_query": query,
            "query": resolved,
            "resolved_query": resolved,
            "preprocess_resolved": preprocess_resolved,
            "preprocess_resolved_by": resolved_by,
        },
    )
