# -*- coding: utf-8 -*-
"""
执行续跑 Replan（S4）：DAG / 闸门 / 缺参后的 action 决策。

执行节点（search、call_tool_*）只汇报事实，通过本模块产出 ``action`` 等 Plan 字段。
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional


def replan_guard_ask_user(thought: str) -> Dict[str, Any]:
    """工具闸门拒绝 → ASK_USER。"""
    return {
        "action": "ASK_USER",
        "thought": thought,
    }


def replan_collect_slots(
    session_id: str,
    tool_name: str,
    params: Dict[str, Any],
    missing: List[str],
    *,
    query: str = "",
    reason: str = "collect_slots",
    ttl_seconds: int = 600,
) -> Dict[str, Any]:
    """缺槽追问 → pending + ASK_USER。"""
    from services.intent.handlers import enter_slot_collection

    thought = enter_slot_collection(
        session_id,
        tool_name,
        dict(params or {}),
        list(missing or []),
        anchor_fallback=query,
        ttl_seconds=ttl_seconds,
        reason=reason,
    )
    return {
        "action": "ASK_USER",
        "thought": thought,
        "intent": tool_name,
        "params": dict(params or {}),
        "missing": list(missing or []),
    }


def find_next_dependent_tool(
    sub_tasks: List[Dict[str, Any]],
    completed_task_ids: List[str],
    allow_no_deps: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    依赖 DAG 中下一可执行的 tool 子任务。

    Params:
        sub_tasks: 子任务列表
        completed_task_ids: 已完成的任务 ID
        allow_no_deps: rag_first 模式允许返回没有 depends_on 的首个 tool 任务
    """
    for task in sub_tasks or []:
        if task.get("route") != "tool" or not task.get("tool_name"):
            continue
        deps = task.get("depends_on") or []
        if deps:
            # 有依赖：检查是否全部完成
            if all(d in completed_task_ids for d in deps):
                return task
        elif allow_no_deps:
            # rag_first：返回第一个无依赖的 tool 任务
            return task
    return None


def replan_dependent_after_rag(
    state: Dict[str, Any],
    completed_tasks: List[str],
) -> Optional[Dict[str, Any]]:
    """
    DEPENDENT 模式：RAG 完成后规划下一 tool 步。

    Returns:
        Plan 字段 patch；无下一 tool 时 ``None``。
    """
    from services.intent.handlers import compute_missing_fields

    next_tool = find_next_dependent_tool(
        state.get("sub_tasks") or [], completed_tasks
    )
    if not next_tool:
        return None

    shared = dict(state.get("slots") or {})
    shared.update(next_tool.get("params") or {})
    tool_name = next_tool.get("tool_name")
    missing = compute_missing_fields(tool_name, shared)

    base: Dict[str, Any] = {
        "completed_tasks": completed_tasks,
        "has_next_task": False,
        "execution_complete": False,
    }

    if missing:
        base.update(
            replan_collect_slots(
                state["session_id"],
                tool_name,
                shared,
                missing,
                query=state.get("query", ""),
                reason="dag_collect_slots",
            )
        )
        return base

    base.update(
        {
            "action": "CALL_TOOL",
            "intent": tool_name,
            "params": shared,
            "current_task_id": next_tool.get("task_id"),
            "has_next_task": True,
        }
    )
    return base


def replan_tool_missing_from_error(
    session_id: str,
    query: str,
    intent: str,
    params: Dict[str, Any],
    shared_params: Dict[str, Any],
    tool_result: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """工具返回缺参错误 → ASK_USER；非缺参错误返回 None。"""
    from services.slot_schema import (
        canonical_name_missing,
        has_person_name,
        is_name_field,
    )

    if tool_result.get("status") != "error":
        return None
    error_msg = tool_result.get("message", "")
    if "缺少必填参数" not in error_msg and "missing" not in error_msg.lower():
        return None
    if has_person_name(params) or has_person_name(shared_params):
        return None

    missing_match = re.search(r"缺少必填参数[：:]\s*(\w+)", error_msg)
    raw_param = missing_match.group(1) if missing_match else None
    missing_param = (
        canonical_name_missing(intent)
        if raw_param and is_name_field(raw_param)
        else (raw_param or canonical_name_missing(intent))
    )
    return replan_collect_slots(
        session_id,
        intent,
        dict(params),
        [missing_param],
        query=query,
        reason="tool_missing_param",
    )


def replan_dag_call_next(
    state: Dict[str, Any],
    next_task: Dict[str, Any],
    completed_tasks: List[str],
) -> Dict[str, Any]:
    """DAG 成功完成一步 → 继续 CALL_TOOL 下一步。"""
    next_params = dict(state.get("slots") or {})
    next_params.update(next_task.get("params") or {})
    return {
        "has_next_task": True,
        "next_task_id": next_task.get("task_id"),
        "intent": next_task.get("tool_name"),
        "params": next_params,
        "current_task_id": next_task.get("task_id"),
        "completed_tasks": completed_tasks,
        "action": "CALL_TOOL",
    }


def replan_after_rag(
    state: Dict[str, Any],
    completed_rag_tasks: List[str],
) -> Dict[str, Any]:
    """
    RAG 完成后统一续跑规划（search_node 唯一入口）。

    处理四种 execution_mode：
    - hybrid + tool_first（默认）：工具已先执行，RAG 收尾即完成
    - hybrid + rag_first（P2b）：先 RAG 制度检索，再按结果决定是否执行 tool
    - dependent：按 DAG 继续下一步 tool（若无 tool 则完成）
    - 其它（search / multi_tool 等）：RAG 直连完成

    Returns:
        Plan 字段 patch（含 execution_complete / action / 续跑字段）。
    """
    execution_mode = state.get("execution_mode", "")

    if execution_mode == "hybrid":
        # P2b: execution_order=rag_first → RAG 完成后启动 tool
        if state.get("execution_order") == "rag_first":
            tool_tasks = state.get("sub_tasks") or []
            next_tool = find_next_dependent_tool(tool_tasks, completed_rag_tasks, allow_no_deps=True)
            if next_tool:
                shared = dict(state.get("slots") or {})
                shared.update(next_tool.get("params") or {})
                from services.intent.handlers import compute_missing_fields

                tool_name = next_tool.get("tool_name")
                missing = compute_missing_fields(tool_name, shared)
                if missing:
                    return {
                        "completed_tasks": list(completed_rag_tasks),
                        "has_next_task": True,
                        "execution_complete": False,
                        **replan_collect_slots(
                            state["session_id"],
                            tool_name,
                            shared,
                            missing,
                            query=state.get("query", ""),
                            reason="rag_first_collect",
                        ),
                    }
                return {
                    "completed_tasks": list(completed_rag_tasks),
                    "has_next_task": True,
                    "execution_complete": False,
                    "action": "CALL_TOOL",
                    "intent": tool_name,
                    "params": shared,
                    "current_task_id": next_tool.get("task_id"),
                }
            return {"execution_complete": True}
        # tool_first（默认）：tool 已先执行，RAG 收尾即完成
        return {"execution_complete": True}

    if execution_mode == "dependent":
        completed_tasks = list(state.get("completed_tasks") or [])
        for tid in completed_rag_tasks:
            if tid and tid not in completed_tasks:
                completed_tasks.append(tid)

        dag_replan = replan_dependent_after_rag(state, completed_tasks)
        if dag_replan is not None:
            return dag_replan
        return {"completed_tasks": completed_tasks, "execution_complete": True}

    # search / multi_tool / LOW_CONFIDENCE 等：RAG 直接完成
    # 但如果 pending 有写工具没完成，要追问用户继续补槽
    if execution_mode in ("", "search") or not execution_mode:
        # 直接从内存读取 pending（state.pending_intent 可能已被覆盖）
        from services.dialogue_manager import dm_pending_raw
        session_id = state.get("session_id", "")
        pending = dm_pending_raw(session_id) if session_id else None
        pending_intent = pending.get("intent") if pending else None
        if pending_intent in ("submit_leave_approval", "submit_reimbursement"):
            pending_params = pending.get("params", {}) if pending else {}
            pending_missing = pending.get("missing_fields", []) if pending else []
            if pending_missing:
                from services.intent.handlers import clarification_question
                thought = clarification_question(pending_intent, pending_missing)
                return {
                    "action": "ASK_USER",
                    "thought": thought,
                    "intent": pending_intent,
                    "pending_params": pending_params,
                    "pending_missing": pending_missing,
                }
        return {"execution_complete": True}

    return {"execution_complete": True}


def replan_dag_leave_missing_submit(
    *,
    session_id: str,
    query: str,
    preview: Dict[str, Any],
    missing_submit: List[str],
    who: str,
    combined: str,
    result: Dict[str, Any],
) -> Dict[str, Any]:
    """
    年假 DAG：余额已查、提交缺天数/日期 → 写 pending + 直出 combined（非 ask_user 节点）。
    """
    ask = (
        f"【请假申请】\n"
        f"请补充 {who} 的"
        + ("请假开始日期" if preview.get("days") else "请假天数与开始日期")
        + ("（例如：从下周一）。" if preview.get("days") else "（例如：请 1 天年假，从下周一）。")
    )
    combined = f"{combined}\n\n{ask}"
    from services.intent.handlers import enter_slot_collection

    enter_slot_collection(
        session_id,
        "submit_leave_approval",
        preview,
        missing_submit,
        anchor_fallback=query,
        ttl_seconds=600,
        reason="dag_collect_slots",
    )
    result["has_next_task"] = False
    result["execution_complete"] = True
    result["keep_pending"] = True
    result["tool_result"] = {
        "status": "success",
        "multi": True,
        "formatted": combined,
    }
    return result


def replan_after_tool(
    execution_mode: str,
    has_rag: bool = True,
    insufficient_balance: bool = False,
    dag_complete: bool = False,
) -> Dict[str, Any]:
    """
    工具节点（call_tool_*）完成后统一续跑规划。

    Params:
        execution_mode: "hybrid" | "dependent" | "parallel" | ""
        has_rag: 是否有待执行的 RAG 任务（search_node 还需跑）
        insufficient_balance: DEPENDENT 余额不足跳末步，完成
        dag_complete: DEPENDENT 所有子任务已完成，无下一 task

    Returns:
        Plan 字段 patch（含 execution_complete / has_next_task）。
    """
    if execution_mode == "dependent" and (insufficient_balance or dag_complete):
        return {"execution_complete": True, "has_next_task": False}

    if execution_mode == "hybrid":
        # 工具完，RAG 留给 search_node 完成
        return {"execution_complete": False, "has_next_task": False}

    if execution_mode == "dependent":
        # DAG 后续由 search_node 的 replan_after_rag 处理
        return {"execution_complete": False, "has_next_task": False}

    # parallel / 空 / unknown：工具全完即完成
    return {"execution_complete": True, "has_next_task": False}
