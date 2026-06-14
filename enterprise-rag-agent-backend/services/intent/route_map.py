# -*- coding: utf-8 -*-
"""
IntentResult → route_intent 纯映射（ind-11 收口）。

**内部 API（Phase 2）**：仅 `services.planning` / LangGraph slot_filling、planner 消费。
勿从 `services.intent` 公共包导入；评估与现网请用 `services.planning.plan_route_and_action`。

不含 action 决策、tool_guard、澄清副作用。
"""
from __future__ import annotations

from typing import Any, Dict, List

from services.guardrails.tool_guard import is_executable_tool
from services.intent.intent_config import INTENT_TO_TOOL, TOOLS_NEED_PERSON_NAME
from services.intent.models import IntentResult, QueryType
from services.slot_schema import (
    canonical_name_missing,
    get_person_name,
    has_person_name,
    normalize_params_for_tool,
)


def _route_payload(
    *,
    intent: str,
    slots: Dict[str, Any],
    missing: List[str],
    **extra: Any,
) -> Dict[str, Any]:
    payload = {
        "intent": intent,
        "slots": dict(slots or {}),
        "missing": list(missing or []),
    }
    payload.update(extra)
    return payload


def subtask_to_dict(st) -> Dict[str, Any]:
    return {
        "task_id": st.task_id,
        "query": st.query,
        "route": st.route,
        "tool_name": st.tool_name,
        "params": dict(st.params),
        "depends_on": list(st.depends_on),
    }


def _execution_order_for_hybrid(
    tool_tasks: list,
    rag_tasks: list,
) -> str:
    """
    判断 HYBRID 路径的执行顺序（P2b）。

    - rag_first: RAG 检索制度/流程/标准后再决定是否执行 tool。
      典型场景：tool 是写操作（submit_*），且 rag 内容涉及「制度/流程/标准/报销/请假」。
    - tool_first（默认）：先查业务数据（工资/考勤/余额），再 RAG 检索补充说明。
    """
    from services.intent.handlers.base_handler import WRITE_TOOLS, RAG_FIRST_KEYWORDS

    has_write = any(st.tool_name in WRITE_TOOLS for st in tool_tasks)
    rag_text = " ".join(st.query for st in rag_tasks)

    if has_write and any(kw in rag_text for kw in RAG_FIRST_KEYWORDS):
        return "rag_first"
    return "tool_first"


def _build_hybrid_result(
    intent_result: IntentResult,
    tool_tasks: List,
    rag_tasks: List,
    execution_order: str | None = None,
) -> Dict[str, Any]:
    # IntentResult.execution_order（来自 classify）优先，否则本地重算
    order = execution_order or intent_result.execution_order or _execution_order_for_hybrid(tool_tasks, rag_tasks)
    shared = dict(intent_result.slots)
    tool_sub = [subtask_to_dict(st) for st in tool_tasks]
    rag_list = [{"task_id": st.task_id, "query": st.query} for st in rag_tasks]
    route = _route_payload(
        intent="HYBRID",
        slots=shared,
        missing=[],
        sub_tasks=tool_sub,
        rag_tasks=rag_list,
        execution_mode="hybrid",
        execution_order=order,
    )
    if intent_result.route_transition:
        route["route_transition"] = intent_result.route_transition
    return route


def _build_parallel_tools_result(
    intent_result: IntentResult,
    tool_tasks: List,
) -> Dict[str, Any]:
    shared = dict(intent_result.slots)
    missing_fields = []
    for st in tool_tasks:
        p = st.params or {}
        has_name = has_person_name(p) or has_person_name(shared)
        if st.tool_name in TOOLS_NEED_PERSON_NAME and not has_name:
            if st.tool_name == "query_attendance":
                att_date = (st.params or {}).get("date") or shared.get("date")
                if not att_date:
                    missing_fields.append(canonical_name_missing(st.tool_name))
            else:
                missing_fields.append(canonical_name_missing(st.tool_name))

    sub_tasks = [subtask_to_dict(st) for st in tool_tasks]
    route = _route_payload(
        intent="MULTI_TOOL",
        slots=shared,
        missing=list(dict.fromkeys(missing_fields)),
        sub_tasks=sub_tasks,
        execution_mode="parallel",
    )
    if intent_result.route_transition:
        route["route_transition"] = intent_result.route_transition
    return route


def _build_tool_result(
    intent_result: IntentResult,
    tool_name: str | None = None,
    params_override: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    intent = tool_name or intent_result.primary_intent
    _params_val = params_override if params_override is not None else intent_result.slots
    params = dict(_params_val) if isinstance(_params_val, dict) else {}

    tool = INTENT_TO_TOOL.get(intent) if intent else None
    if not tool and is_executable_tool(intent):
        tool = intent
    if not is_executable_tool(tool):
        return _route_payload(
            intent="LOW_CONFIDENCE",
            slots=params,
            missing=[],
        )

    params = normalize_params_for_tool(tool, params)
    has_name = has_person_name(params)
    person_name = get_person_name(params)

    missing_fields = []
    if tool == "query_attendance":
        if not person_name and not params.get("date"):
            missing_fields = [canonical_name_missing(tool)]
    elif not has_name and tool in TOOLS_NEED_PERSON_NAME:
        missing_fields = [canonical_name_missing(tool)]

    # DEBUG 日志
    import logging
    logger = logging.getLogger(__name__)
    logger.info("[_build_tool_result] tool=%r params=%r has_name=%r person_name=%r missing=%r",
                 tool, params, has_name, person_name, missing_fields)

    route = _route_payload(
        intent=tool,
        slots=params,
        missing=missing_fields,
    )

    # 透传降级场景的 route_transition（含 pending_leave_intent 信息）
    if intent_result.route_transition:
        route["route_transition"] = intent_result.route_transition
    if getattr(intent_result, "route_source", None) == "rules:slot_fallback":
        route["route_source"] = "rules:slot_fallback"

    return route


def map_intent_to_route(intent_result: IntentResult) -> Dict[str, Any]:
    """IntentResult → route_intent / params / missing / sub_tasks（无 action）。"""
    if intent_result.query_type == QueryType.RAG_QUERY:
        return _route_payload(
            intent="SEARCH",
            slots={},
            missing=[],
        )

    if intent_result.query_type == QueryType.TOOL_QUERY:
        sub_tasks = intent_result.sub_tasks or []
        tool_tasks = [st for st in sub_tasks if st.route == "tool" and st.tool_name]
        rag_tasks = [st for st in sub_tasks if st.route == "rag"]
        if intent_result.primary_intent == "HYBRID" or (tool_tasks and rag_tasks):
            return _build_hybrid_result(intent_result, tool_tasks, rag_tasks,
                                        execution_order=intent_result.execution_order)
        if len(tool_tasks) > 1:
            return _build_parallel_tools_result(intent_result, tool_tasks)
        if len(tool_tasks) == 1:
            st = tool_tasks[0]
            merged = dict(intent_result.slots)
            merged.update(st.params or {})
            return _build_tool_result(
                intent_result, tool_name=st.tool_name, params_override=merged
            )
        return _build_tool_result(intent_result)

    if intent_result.query_type == QueryType.TOOL_ACTION:
        tool = intent_result.primary_intent
        if not is_executable_tool(tool):
            params_val = intent_result.slots
            return _route_payload(
                intent="LOW_CONFIDENCE",
                slots=dict(params_val) if isinstance(params_val, dict) else {},
                missing=[],
            )
        params_val = intent_result.slots
        params = dict(params_val) if isinstance(params_val, dict) else {}
        anchor = params.pop("_anchor_query", None)
        missing = list(intent_result.missing or [])
        if not missing and tool == "submit_leave_approval":
            from services.intent.handlers.leave_handler import submit_leave_missing_fields

            missing = submit_leave_missing_fields(params)
        if not missing and tool == "submit_reimbursement":
            from services.intent.handlers.reimburse_handler import (
                compute_reimburse_missing as reimburse_missing_fields,
            )

            missing = reimburse_missing_fields(params)
        if anchor:
            params["_anchor_query"] = anchor
        return _route_payload(
            intent=tool,
            slots=params,
            missing=missing,
        )

    if intent_result.query_type == QueryType.DEPENDENT_TASKS:
        from services.intent import build_task_dag, get_execution_plan

        dag = build_task_dag(intent_result.sub_tasks)
        plan = get_execution_plan(intent_result.sub_tasks)

        return _route_payload(
            intent="DEPENDENT_TASKS",
            slots=intent_result.slots,
            missing=[],
            sub_tasks=[
                {
                    "task_id": st.task_id,
                    "query": st.query,
                    "route": st.route,
                    "tool_name": st.tool_name,
                    "params": st.params,
                    "depends_on": st.depends_on,
                }
                for st in intent_result.sub_tasks
            ],
            dag=dag.to_dict(),
            execution_layers=plan["parallel_groups"],
            execution_mode="dependent",
        )

    if intent_result.query_type == QueryType.LOW_CONFIDENCE:
        return _route_payload(
            intent="LOW_CONFIDENCE",
            slots=intent_result.slots,
            missing=[],
        )

    return _route_payload(
        intent="SEARCH",
        slots={},
        missing=[],
    )
