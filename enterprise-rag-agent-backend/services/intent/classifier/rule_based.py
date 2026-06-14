# -*- coding: utf-8 -*-
"""
意图分类核心（P0-4 / Phase 4）：单句/多句规则分类与参数抽取。

不含 `classify_intent` 入口与 pending 续接；后者在 classifier.py / classifier_pending.py。
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

_logger = logging.getLogger(__name__)

from config import Config
from services.intent.confidence import calculate_confidence, calculate_scores
from services.intent.dependency import analyze_dependencies, has_dependencies
from services.intent.handlers.leave_handler import (
    is_leave_submit_request,
    parse_leave_submit_params,
)
from services.intent.handlers.leave_handler import submit_leave_missing_fields
from services.slot_schema import (
    _load_known_names,
    canonical_name_missing,
    get_person_name,
    has_person_name,
    is_likely_person_name,
    missing_includes_name,
)
from services.intent.models import ConfidenceLevel, IntentResult, QueryType, RuleScore, SubTask
from services.intent.handlers.reimburse_handler import parse_reimburse_params, reimburse_missing_fields
from services.intent.rules_config import (
    ACTION_KEYWORDS,
    KNOWLEDGE_OBJECTS,
    PERSONAL_LEAVE_REGEX,
    RAG_PHRASES,
    TOOL_KEYWORDS,
    has_leave_action_context,
    has_reimburse_action_context,
    match_ambiguous_action_intent,
    match_reimburse_submit_intent,
    match_attendance_policy_inquiry,
    match_strong_rag_phrase,
    match_employee_info_inquiry,
    match_employee_leave_inquiry,
    match_strong_tool_phrase,
    match_unscoped_submit_intent,
    needs_search,
    needs_tool_call,
)

TOOL_NAME_MAP = {
    "attendance": "query_attendance",
    "salary": "query_salary",
    "department": "query_employee_info",
    "leave_status": "get_approval_status",
    "leave_balance": "query_leave_balance",
    "leave_apply": "submit_leave_approval",
}

NAME_STOPWORDS = frozenset({
    "我的", "你的", "他的", "哪个", "哪些",
    "最近", "本周", "本月", "今年", "上周", "昨天", "今天", "明天",
})


def extract_name(query: str, known_names: Optional[List[str]] = None) -> Optional[str]:
    """
    通用姓名提取（兜底用）。

    【L1 NER 优先】
    先调用 GLiNER NER 服务提取 person 实体，再 fallback 到正则。
    读工具的专属提取已迁移到 BaseReadToolHandler._extract_read_name()。
    写工具的专属提取已迁移到 LeaveHandler._extract_leave_name() /
    ReimburseHandler._extract_reimburse_name()。
    此函数仅作为 fallback：NER > 已知员工库 > 正则 patterns。
    """
    from services.intent.nlu.entities import extract_person as ner_extract_person
    from services.intent.nlu.entities import _is_likely_name

    # L1: NER 优先（宽松合理性检查，不强制要求员工库）
    # 员工库校验推迟到工具真正执行时再判断
    if Config.GLINER_ENABLED:
        ner_name = ner_extract_person(query)
        if ner_name and _is_likely_name(ner_name):
            return ner_name

    # Fallback: 已知员工库（精确匹配）
    for name in sorted(_load_known_names(known_names), key=len, reverse=True):
        if name in query:
            return name

    known = _load_known_names(known_names)
    patterns = [
        r"([\u4e00-\u9fa5]{2,4})的年假",
        r"([\u4e00-\u9fa5]{2,4})的婚假",
        r"([\u4e00-\u9fa5]{2,4})的病假",
        r"([\u4e00-\u9fa5]{2,4})的考勤",
        r"([\u4e00-\u9fa5]{2,4})的工资",
        r"([\u4e00-\u9fa5]{2,4})在哪个部门",
        r"([\u4e00-\u9fa5]{2,4})(?:最近|本周|本月|今年)?请假了吗",
        r"([\u4e00-\u9fa5]{2,4})的请假(?:记录|情况|审批|信息)?",
        r"([\u4e00-\u9fa5]{2,4})请过假",
        r"查询([\u4e00-\u9fa5]{2,4}?)(?:的)?信息",
        r"查([\u4e00-\u9fa5]{2,4}?)(?:的)?(?:信息|资料)",
    ]
    for name in sorted(known, key=len, reverse=True):
        if re.search(rf"{re.escape(name)}审批(?:状态|进度|情况)?", query):
            return name
    q = query.strip()
    if not re.match(r"^(?:查询|查|发起)", q):
        m = re.search(r"^([\u4e00-\u9fa5]{2,3})审批(?:状态|进度|情况)", q)
        if m and m.group(1) not in NAME_STOPWORDS and m.group(1) in known:
            return m.group(1)
        m = re.search(r"^([\u4e00-\u9fa5]{2,3})请假(?:记录|情况|审批)", q)
        if m and m.group(1) not in NAME_STOPWORDS and m.group(1) in known:
            return m.group(1)
    for pattern in patterns:
        match = re.search(pattern, query)
        if match:
            name = match.group(1)
            if name not in NAME_STOPWORDS and name in known:
                return name
    return None


def extract_date(query: str) -> Optional[str]:
    """从查询中提取日期 YYYY-MM-DD（L1 NER 优先）。"""
    from services.intent.nlu.entities import extract_date as ner_extract_date

    if Config.GLINER_ENABLED:
        ner_date = ner_extract_date(query)
        if ner_date:
            return ner_date

    m = re.search(
        r"(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})",
        query,
    )
    if not m:
        return None
    y, mo, d = m.groups()
    return f"{y}-{int(mo):02d}-{int(d):02d}"


def enrich_attendance_params(query: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """补齐考勤查询参数（日期、状态筛选）"""
    p = dict(params or {})
    if not p.get("date"):
        d = extract_date(query)
        if d:
            p["date"] = d
    if not p.get("status"):
        if "迟到" in query:
            p["status"] = "late"
        elif "缺勤" in query:
            p["status"] = "absent"
        elif "请假" in query and "谁" in query:
            p["status"] = "leave"
    return p


def attendance_missing_fields(query: str, params: Dict[str, Any]) -> List[str]:
    """
    考勤工具：有姓名或日期即可查询。
    「2026-05-17 谁迟到了」只需 date，不应追问 name。
    """
    p = enrich_attendance_params(query, params)
    if p.get("name") or p.get("date"):
        return []
    return ["name"]


def determine_type(
    query: str,
    context: Optional[str] = None,
) -> Tuple[QueryType, Optional[str], RuleScore, ConfidenceLevel, float]:
    """
    判断单个查询的类型和工具名称（表驱动，见 type_rules.py）。
    """
    rag_score, tool_score, action_score, matched_keywords = calculate_scores(query)
    confidence, level, rule_score = calculate_confidence(rag_score, tool_score, action_score)
    rule_score.matched_keywords = matched_keywords

    from services.intent.type_rules import match_type_rules

    query_type, tool_name, rule_score, level, confidence, _rule_name = match_type_rules(
        query, context, rule_score, level, confidence
    )
    return query_type, tool_name, rule_score, level, confidence


def classify_single(query: str, known_names: Optional[List[str]] = None) -> IntentResult:
    """
    分类单个查询（带置信度）。

    【Handler 模式】
    - 意图分类只判类型/工具
    - 姓名和工具专属槽位由对应 Handler.extract_name_from_query() 提取
    """
    from services.intent.type_rules import match_type_rules
    from services.intent.handlers import get_handler

    rag_score, tool_score, action_score, matched_keywords = calculate_scores(query)
    confidence, level, rule_score = calculate_confidence(rag_score, tool_score, action_score)
    rule_score.matched_keywords = matched_keywords
    query_type, tool_name, rule_score, level, confidence, rule_name = match_type_rules(
        query, None, rule_score, level, confidence
    )

    params: Dict[str, Any] = {}
    missing_fields: List[str] = []

    # 读工具和写工具：姓名提取交给 Handler
    if tool_name and query_type in (QueryType.TOOL_QUERY, QueryType.TOOL_ACTION):
        handler = get_handler(tool_name)
        if handler and hasattr(handler, "extract_name_from_query"):
            extracted = handler.extract_name_from_query(query)
            if extracted:
                # 读工具用 name，写工具用 employee_name（apply_person_name 统一处理）
                params["name"] = extracted

    # 如果通用 extract_name 有结果（兜底），也合并（读工具场景）
    if not params.get("name"):
        name = extract_name(query, known_names)
        if name:
            params["name"] = name

    # 按工具类型补槽位
    if query_type == QueryType.TOOL_ACTION and tool_name == "submit_leave_approval":
        from services.intent.handlers.leave_handler import (
            parse_leave_submit_params,
            submit_leave_missing_fields,
        )

        params.update(parse_leave_submit_params(query))
        missing_fields = submit_leave_missing_fields(params)
        # 无姓名时降级为读工具，让 query_leave_balance 从 pending 继承姓名后触发写操作
        if not params.get("name") and (
            "name" in missing_fields or "employee_name" in missing_fields
        ):
            from services.slot_schema import canonical_name_missing

            # 【关键】保留已解析的请假槽位（leave_type, days, start_date）
            fallback_slots = {k: v for k, v in params.items() if k != "name"}
            fallback_slots["_pending_params"] = dict(params)

            return IntentResult(
                query_type=QueryType.TOOL_QUERY,
                primary_intent="query_leave_balance",
                slots=fallback_slots,
                missing=[canonical_name_missing("query_leave_balance")],
                reasoning=[
                    f"类型: TOOL_QUERY, 工具: query_leave_balance",
                    f"注: submit_leave_approval 降级 — 姓名缺失({missing_fields})，但已解析请假信息({list(params.keys())})",
                ],
                confidence=0.85,
                confidence_level=ConfidenceLevel.MEDIUM,
                rule_scores=rule_score,
                route_source="rules:slot_fallback",
                route_transition="pending_leave:submit_leave_approval",
                matched_type_rule="leave_submit",
            )
    elif query_type == QueryType.TOOL_ACTION and tool_name == "submit_reimbursement":
        from services.intent.handlers.reimburse_handler import (
            parse_reimburse_params,
            reimburse_missing_fields,
        )

        params.update(parse_reimburse_params(query))
        params["_anchor_query"] = query
        missing_fields = reimburse_missing_fields(params)
    elif query_type == QueryType.TOOL_QUERY:
        if tool_name == "query_attendance":
            from services.intent.classifier.rule_based import (
                enrich_attendance_params,
                attendance_missing_fields,
            )

            params = enrich_attendance_params(query, params)
            missing_fields = attendance_missing_fields(query, params)
        elif not params.get("name"):
            from services.slot_schema import canonical_name_missing

            missing_fields = [canonical_name_missing(tool_name)]

    return IntentResult(
        query_type=query_type,
        primary_intent=tool_name,
        slots=params,
        missing=missing_fields,
        reasoning=[f"类型: {query_type.value}, 工具: {tool_name}"],
        confidence=confidence,
        confidence_level=level,
        rule_scores=rule_score,
        route_source="rules",
        matched_type_rule=rule_name,
    )


def _classify_multi_unscoped_check(full_query: str) -> Optional[IntentResult]:
    """检查 unscoped submit 意图，是则直接返回低置信度结果。"""
    if not match_reimburse_submit_intent(full_query):
        unscoped = match_unscoped_submit_intent(full_query)
        if unscoped:
            return _low_confidence_result(full_query, unscoped)
    return None


def _classify_multi_single_task(
    part: str,
    full_query: str,
    index: int,
    known_names: Optional[List[str]],
) -> Tuple[SubTask, RuleScore, float]:
    """
    将单个 part 分类为一个 SubTask。

    Returns:
        (sub_task, rule_score, confidence)
    """
    from services.intent.handlers import get_handler

    task_type, tool_name, rule_score, level, conf = determine_type(part, context=full_query)

    name: Optional[str] = None
    handler = get_handler(tool_name) if tool_name else None
    if handler and hasattr(handler, "extract_name_from_query"):
        name = handler.extract_name_from_query(part)
    if not name:
        name = extract_name(part, known_names)

    route = "tool" if task_type in [QueryType.TOOL_QUERY, QueryType.TOOL_ACTION] else "rag"

    task_params: Dict[str, Any] = {"Name": name} if name else {}
    if tool_name == "submit_leave_approval":
        from services.intent.handlers.leave_handler import parse_leave_submit_params

        task_params.update(parse_leave_submit_params(part))

    sub_task = SubTask(
        task_id=f"T{index + 1}",
        query=part,
        route=route,
        tool_name=tool_name,
        params=task_params,
    )
    return sub_task, rule_score, conf


def _apply_shared_name(sub_tasks: List[SubTask], shared_name: str) -> List[SubTask]:
    """将 shared_name 回填到所有需要姓名的 tool 子任务。"""
    from services.slot_schema import TOOLS_NEED_PERSON_NAME, apply_person_name

    for st in sub_tasks:
        if st.route == "tool" and st.tool_name in TOOLS_NEED_PERSON_NAME:
            if not st.params.get("name") and not st.params.get("Name") and not st.params.get("employee_name"):
                st.params = apply_person_name(
                    st.params, shared_name, st.tool_name, intent_layer=True
                )
    return sub_tasks


def _classify_multi_reimburse(
    sub_tasks: List[SubTask],
    full_query: str,
    confidences: List[float],
    shared_name: Optional[str],
) -> Optional[IntentResult]:
    """
    报销提交特殊处理：检查姓名是否缺失、是否有依赖。

    Returns:
        IntentResult if reimburse-specific logic applies, else None.
    """
    reimburse_st = [st for st in sub_tasks if st.tool_name == "submit_reimbursement"]
    if not reimburse_st or not match_reimburse_submit_intent(full_query):
        return None

    from services.slot_schema import (
        apply_person_name,
        get_person_name,
        missing_includes_name,
    )

    rt = reimburse_st[0]
    merged = dict(rt.params or {})
    merged.update(parse_reimburse_params(full_query))
    merged["_anchor_query"] = full_query
    if shared_name:
        merged = apply_person_name(
            merged, shared_name, "submit_reimbursement", intent_layer=True
        )
    missing = reimburse_missing_fields(merged)
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.5

    if missing_includes_name(missing) or not get_person_name(merged):
        return IntentResult(
            query_type=QueryType.TOOL_ACTION,
            primary_intent="submit_reimbursement",
            slots=merged,
            missing=missing,
            reasoning=["报销提交: 先补姓名"],
            sub_tasks=sub_tasks,
            confidence=0.9,
            confidence_level=ConfidenceLevel.HIGH,
            rule_scores=RuleScore(),
        )

    if has_dependencies(sub_tasks):
        return IntentResult(
            query_type=QueryType.DEPENDENT_TASKS,
            slots=merged,
            reasoning=["报销检索 + 提交依赖"],
            sub_tasks=sub_tasks,
            confidence=avg_confidence,
            confidence_level=ConfidenceLevel.MEDIUM,
        )

    return None


def _classify_multi_leave_priority(
    sub_tasks: List[SubTask],
    full_query: str,
    shared_name: Optional[str],
) -> Optional[IntentResult]:
    """
    强 Tool Phrase + leave 上下文优先：多子任务中检测请假提交意图。

    Returns:
        IntentResult if leave-strong-phrase priority applies, else None.
    """
    if len(sub_tasks) <= 1 or has_dependencies(sub_tasks):
        return None

    for st in reversed(sub_tasks):
        if (
            st.tool_name == "submit_leave_approval"
            and match_strong_tool_phrase(st.query)
            and (
                has_leave_action_context(st.query)
                or has_leave_action_context(full_query)
            )
            and not match_unscoped_submit_intent(full_query)
        ):
            _, tool_name, rule_score, level, conf = determine_type(
                st.query, context=full_query
            )
            merged = dict(st.params)
            if shared_name:
                merged.setdefault("name", shared_name)
            return IntentResult(
                query_type=QueryType.TOOL_ACTION,
                primary_intent=tool_name,
                slots=merged,
                reasoning=["强 Tool Phrase 优先执行意图"],
                sub_tasks=sub_tasks,
                confidence=conf,
                confidence_level=level,
                rule_scores=rule_score,
            )

    return None


def _execution_order_for_hybrid(tool_st: list, rag_st: list) -> str:
    """判断 HYBRID 路径执行顺序（默认 tool_first，submit+制度词 → rag_first）。"""
    from services.intent.handlers.base_handler import WRITE_TOOLS, RAG_FIRST_KEYWORDS

    has_write = any(st.tool_name in WRITE_TOOLS for st in tool_st)
    rag_text = " ".join(st.query for st in rag_st)
    if has_write and any(kw in rag_text for kw in RAG_FIRST_KEYWORDS):
        return "rag_first"
    return "tool_first"


def _classify_multi_build_result(
    sub_tasks: List[SubTask],
    confidences: List[float],
    shared_name: Optional[str],
) -> IntentResult:
    """
    根据 sub_tasks 的路由分布构建最终 IntentResult。

    处理路径：
    - 依赖任务 → DEPENDENT_TASKS
    - 单任务 → 直接返回
    - 工具 + 知识库混合 → HYBRID
    - 全知识库 → RAG_QUERY
    - 工具查询 → TOOL_QUERY
    """
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.5
    _logger.info(
        "[_classify_multi_build_result] sub_tasks=%d shared_name=%r deps=%r",
        len(sub_tasks), shared_name, [st.depends_on for st in sub_tasks],
    )

    if has_dependencies(sub_tasks):
        result = IntentResult(
            query_type=QueryType.DEPENDENT_TASKS,
            slots={"name": shared_name} if shared_name else {},
            reasoning=["检测到任务依赖"],
            sub_tasks=sub_tasks,
            confidence=avg_confidence,
            confidence_level=ConfidenceLevel.MEDIUM,
        )
        _logger.info("[_classify_multi_build_result] DEPENDENT_TASKS slots=%r", result.slots)
        return result

    if len(sub_tasks) == 1:
        task_type, tool_name, rule_score, level, conf = determine_type(
            sub_tasks[0].query
        )
        return IntentResult(
            query_type=task_type,
            primary_intent=tool_name,
            slots=sub_tasks[0].params,
            reasoning=[],
            sub_tasks=sub_tasks,
            confidence=conf,
            confidence_level=level,
            rule_scores=rule_score,
        )

    tool_st = [st for st in sub_tasks if st.route == "tool" and st.tool_name]
    rag_st = [st for st in sub_tasks if st.route == "rag"]

    if tool_st and rag_st:
        return IntentResult(
            query_type=QueryType.TOOL_QUERY,
            primary_intent="HYBRID",
            slots={"name": shared_name} if shared_name else {},
            reasoning=["工具查询 + 知识库检索"],
            sub_tasks=sub_tasks,
            confidence=avg_confidence,
            confidence_level=ConfidenceLevel.MEDIUM,
            execution_order=_execution_order_for_hybrid(tool_st, rag_st),
        )

    if all(st.route == "rag" for st in sub_tasks):
        return IntentResult(
            query_type=QueryType.RAG_QUERY,
            slots={"name": shared_name} if shared_name else {},
            reasoning=[],
            sub_tasks=sub_tasks,
            confidence=avg_confidence,
            confidence_level=ConfidenceLevel.MEDIUM,
        )

    return IntentResult(
        query_type=QueryType.TOOL_QUERY,
        slots={"name": shared_name} if shared_name else {},
        reasoning=[],
        sub_tasks=sub_tasks,
        confidence=avg_confidence,
        confidence_level=ConfidenceLevel.MEDIUM,
    )


def classify_multi(parts: List[str], known_names: Optional[List[str]] = None) -> IntentResult:
    """
    分类多个查询（带置信度）。

    【Handler 模式】
    - 每个子任务的姓名提取走对应 Handler.extract_name_from_query()
    - 无对应 Handler 时才 fallback 到通用 extract_name
    """
    full_query = "，".join(parts)

    # 1. Unscoped submit 检查
    unscoped_result = _classify_multi_unscoped_check(full_query)
    if unscoped_result is not None:
        return unscoped_result

    # 2. 构建每个 part 的 SubTask
    sub_tasks: List[SubTask] = []
    confidences: List[float] = []
    shared_name: Optional[str] = None

    for i, part in enumerate(parts):
        sub_task, rule_score, conf = _classify_multi_single_task(
            part, full_query, i, known_names
        )
        confidences.append(conf)
        sub_tasks.append(sub_task)

        name = sub_task.params.get("name") or sub_task.params.get("Name") or sub_task.params.get("employee_name")
        if name and shared_name is None:
            shared_name = name

    # 3. 回填 shared_name
    if shared_name:
        sub_tasks = _apply_shared_name(sub_tasks, shared_name)

    # 4. 依赖分析
    sub_tasks = analyze_dependencies(sub_tasks, full_query=full_query)

    # 5. 报销特殊处理
    reimburse_result = _classify_multi_reimburse(
        sub_tasks, full_query, confidences, shared_name
    )
    if reimburse_result is not None:
        return reimburse_result

    # 6. 请假强 Phrase 优先
    leave_result = _classify_multi_leave_priority(sub_tasks, full_query, shared_name)
    if leave_result is not None:
        return leave_result

    # 7. 构建最终结果
    return _classify_multi_build_result(sub_tasks, confidences, shared_name)

def _low_confidence_result(query: str, reason: str) -> IntentResult:
    """规则层判定需用户澄清。"""
    return IntentResult(
        query_type=QueryType.LOW_CONFIDENCE,
        primary_intent=None,
        slots={},
        reasoning=[f"需澄清:{reason}"],
        confidence=0.0,
        confidence_level=ConfidenceLevel.LOW,
        rule_scores=RuleScore(),
    )
