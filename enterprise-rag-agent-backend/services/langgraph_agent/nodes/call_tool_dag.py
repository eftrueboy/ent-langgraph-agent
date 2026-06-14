# -*- coding: utf-8 -*-
"""单工具与 DEPENDENT_TASKS（DAG）执行（P0-4）。"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from services.dialogue_manager import dm_clear
from services.slot_schema import (
    get_person_name,
    normalize_params_for_tool,
)
from services.tool_service import compose_tool_answer, execute_tool, generate_fallback_summary
from services.planning.replan import (
    replan_after_tool,
    replan_dag_call_next,
    replan_dag_leave_missing_submit,
    replan_tool_missing_from_error,
)
from ..state import AgentState, Message
from ._helpers import (
    _format_direct_tool_answer,
    _finalize_tool_result,
    _prepare_tool_call_args,
)
from .call_tool_guard import CallToolContext

logger = logging.getLogger(__name__)


def _preview_leave_submit_params(
    state: Dict[str, Any],
    next_task: Dict[str, Any],
    execution_variables: Dict[str, Any],
) -> Dict[str, Any]:
    """预览 DAG 下一请假任务合并后的参数（用于缺槽/余额校验）。"""
    from services.intent.handlers.leave_handler import (
        ensure_leave_end_date,
        parse_leave_submit_params,
    )
    from services.variable_binding import bind_variables

    merged = dict(state.get("slots") or {})
    task_params = bind_variables(
        dict(next_task.get("params") or {}), execution_variables or {}
    )
    task_params.update(parse_leave_submit_params(next_task.get("query", "")))
    merged.update(task_params)
    merged = normalize_params_for_tool("submit_leave_approval", merged)
    if not get_person_name(merged):
        who = get_person_name(dict(state.get("slots") or {}))
        if who:
            from services.slot_schema import apply_person_name

            merged = apply_person_name(merged, who, "submit_leave_approval")
    return ensure_leave_end_date(merged)


def prepare_tool_params(ctx: CallToolContext) -> tuple[str, Dict[str, Any]]:
    """按 execution_mode 规范化 intent 与 args。"""
    state = ctx.state
    intent = ctx.intent
    params = dict(ctx.params)
    shared_params = dict(state.get("slots") or {})
    execution_mode = state.get("execution_mode", "")

    if execution_mode == "dependent":
        sub_tasks = state.get("sub_tasks", [])
        current_task_id = state.get("current_task_id", "")
        current_task = next(
            (t for t in sub_tasks if t.get("task_id") == current_task_id),
            None,
        )
        task_params = (current_task or {}).get("params") or params
        intent = (current_task or {}).get("tool_name") or intent
        variables = state.get("execution_variables", {})
        params = _prepare_tool_call_args(
            intent, task_params, shared_params, variables
        )
        logger.info(
            "call_tool_dag_params_prepared",
            extra={
                "session_id": ctx.session_id,
                "task_id": current_task_id,
                "intent": intent,
            },
        )
    elif intent == "submit_leave_approval":
        from services.intent.handlers.leave_handler import ensure_leave_end_date

        params = normalize_params_for_tool(intent, shared_params)
        params = ensure_leave_end_date(params)
    elif intent == "submit_reimbursement":
        params = normalize_params_for_tool(intent, shared_params)
        params.pop("_anchor_query", None)

    return intent, params


def try_handle_missing_param(
    ctx: CallToolContext,
    intent: str,
    params: Dict[str, Any],
    tool_result: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """工具返回缺参错误时进入 replan 补槽。"""
    return replan_tool_missing_from_error(
        ctx.session_id,
        ctx.query,
        intent,
        params,
        dict(ctx.state.get("slots") or {}),
        tool_result,
    )


def _dag_direct_out(
    ctx: CallToolContext,
    combined: str,
    result: Dict[str, Any],
) -> Dict[str, Any]:
    direct = _format_direct_tool_answer(combined)
    result["full_answer"] = direct
    result["skip_executor"] = True
    result["history"] = [
        Message(role="user", content=ctx.state["query"]),
        Message(role="assistant", content=direct),
    ]
    return _finalize_tool_result(ctx.session_id, result)


def finish_dependent_execution(
    ctx: CallToolContext,
    intent: str,
    params: Dict[str, Any],
    tool_result: Dict[str, Any],
    dag_pairs: List[tuple],
) -> Dict[str, Any]:
    """DAG 模式：变量提取、下一任务或拼接直出。"""
    from services.variable_binding import extract_variables

    state = ctx.state
    current_task_id = state.get("current_task_id", "")
    extracted_vars = extract_variables(intent, tool_result)
    logger.info(
        "call_tool_dag_variables_extracted",
        extra={
            "session_id": ctx.session_id,
            "task_id": current_task_id,
            "variable_keys": sorted(extracted_vars.keys()),
        },
    )

    completed_tasks = list(state.get("completed_tasks") or [])
    if current_task_id:
        completed_tasks.append(current_task_id)

    existing_vars = dict(state.get("execution_variables") or {})
    existing_vars.update(extracted_vars)

    sub_tasks = state.get("sub_tasks", [])
    pending_tasks = [
        t for t in sub_tasks if t.get("task_id") not in completed_tasks
    ]

    result: Dict[str, Any] = {
        "tool_result": tool_result,
        "dag_tool_pairs": dag_pairs,
        "completed_tasks": completed_tasks,
        "execution_variables": existing_vars,
    }

    if pending_tasks and tool_result.get("status") == "success":
        next_task = pending_tasks[0]
        remaining = existing_vars.get("remaining_days")
        if next_task.get("tool_name") == "submit_leave_approval":
            preview = _preview_leave_submit_params(
                state, next_task, existing_vars
            )
            from services.intent.handlers import get_handler

            handler = get_handler("submit_leave_approval")
            missing_submit = handler.missing_fields(preview) if handler else []
            requested_days = preview.get("days")
            try:
                requested_days = (
                    int(requested_days) if requested_days is not None else None
                )
            except (TypeError, ValueError):
                requested_days = None

            who = get_person_name(preview) or get_person_name(
                dict(state.get("slots") or {})
            ) or "该员工"
            combined = compose_tool_answer(state["query"], dag_pairs)

            if missing_submit and (
                remaining is None or int(remaining) > 0
            ):
                replan_dag_leave_missing_submit(
                    session_id=ctx.session_id,
                    query=state.get("query", ""),
                    preview=preview,
                    missing_submit=missing_submit,
                    who=who,
                    combined=combined,
                    result=result,
                )
                logger.info(
                    "call_tool_dag_leave_missing_submit",
                    extra={
                        "session_id": ctx.session_id,
                        "missing_fields": list(missing_submit),
                    },
                )
                return _dag_direct_out(
                    ctx, result["tool_result"]["formatted"], result
                )

            rem = int(remaining) if remaining is not None else None
            insufficient = (
                rem is not None
                and rem <= 0
                or (
                    rem is not None
                    and requested_days is not None
                    and rem < requested_days
                )
            )
            if insufficient:
                completed_tasks.append(next_task.get("task_id"))
                result["completed_tasks"] = completed_tasks
                if requested_days is not None and rem is not None and rem < requested_days:
                    skip_note = (
                        f"【请假申请】\n"
                        f"⚠️ {who} 当前年假剩余 {rem} 天，"
                        f"无法提交 {requested_days} 天年假申请。"
                    )
                else:
                    skip_note = (
                        f"【请假申请】\n"
                        f"⚠️ {who} 当前年假剩余 0 天，未自动提交请假申请。"
                    )
                combined = f"{combined}\n\n{skip_note}"
                result.update(replan_after_tool("dependent", insufficient_balance=True))
                result["tool_result"] = {
                    "status": "success",
                    "multi": True,
                    "formatted": combined,
                }
                logger.info(
                    "call_tool_dag_leave_insufficient_balance",
                    extra={
                        "session_id": ctx.session_id,
                        "remaining_days": rem,
                        "requested_days": requested_days,
                    },
                )
                return _dag_direct_out(ctx, combined, result)

        result.update(replan_dag_call_next(state, next_task, completed_tasks))
        return result

    result.update(replan_after_tool("dependent", dag_complete=True))
    combined = compose_tool_answer(state["query"], dag_pairs)
    result["tool_result"] = {
        "status": "success",
        "multi": True,
        "formatted": combined,
    }
    logger.info("call_tool_dag_completed_skip_executor", extra={"session_id": ctx.session_id})
    return _dag_direct_out(ctx, combined, result)


def run_single_or_dependent(ctx: CallToolContext) -> Dict[str, Any]:
    """默认单工具路径；dependent 时走 DAG 续跑。"""
    state = ctx.state
    execution_mode = state.get("execution_mode", "")
    logger.info(
        "run_single_or_dependent_ENTER",
        extra={
            "session_id": ctx.session_id,
            "execution_mode": execution_mode,
            "ctx_intent": ctx.intent,
            "ctx_params": ctx.params,
            "state_slots": state.get("slots"),
            "state_missing": state.get("missing"),
            "sub_tasks": state.get("sub_tasks"),
        },
    )
    try:
        intent, params = prepare_tool_params(ctx)
        tool_result = execute_tool({"tool": intent, "args": params})
        logger.info(
            "call_tool_executed",
            extra={
                "session_id": ctx.session_id,
                "intent": intent,
                "params_preview": {k: v for k, v in params.items() if k != "_anchor_query"},
                "status": tool_result.get("status"),
            },
        )

        missing = try_handle_missing_param(ctx, intent, params, tool_result)
        if missing is not None:
            logger.info("run_single_or_dependent RETURN: try_handle_missing_param -> ASK_USER")
            return missing

        dag_pairs = list(state.get("dag_tool_pairs") or [])
        tool_call_record = {"tool": intent, "args": params}
        dag_pairs.append((tool_call_record, tool_result))
        result: Dict[str, Any] = {
            "tool_result": tool_result,
            "dag_tool_pairs": dag_pairs,
        }

        if execution_mode == "dependent":
            dag_result = finish_dependent_execution(
                ctx, intent, params, tool_result, dag_pairs
            )
            logger.info(
                "run_single_or_dependent RETURN: dependent dag result action=%r",
                dag_result.get("action"),
            )
            return dag_result

        if tool_result.get("status") in ("success", "error"):
            formatted = generate_fallback_summary(tool_call_record, tool_result)
            direct = _format_direct_tool_answer(formatted)
            result["tool_result"] = {**tool_result, "formatted": formatted}
            result["full_answer"] = direct
            result["skip_executor"] = True
            result["history"] = [
                Message(role="user", content=state["query"]),
                Message(role="assistant", content=direct),
            ]
            logger.info(
                "call_tool_single_direct_output",
                extra={
                    "session_id": ctx.session_id,
                    "intent": intent,
                    "formatted_preview": repr(formatted)[:300],
                },
            )
            return _finalize_tool_result(ctx.session_id, result)

        logger.info("run_single_or_dependent RETURN: fallback")
        return result

    except (RuntimeError, ValueError, TypeError, KeyError, AttributeError) as exc:
        logger.exception(
            "call_tool_execution_failed",
            extra={
                "session_id": ctx.session_id,
                "intent": ctx.intent,
                "error_type": type(exc).__name__,
                "error": str(exc)[:200],
            },
        )
        dm_clear(ctx.session_id, reason="tool_error")
        return {"error": str(exc), "thought": f"工具执行失败: {exc}"}
