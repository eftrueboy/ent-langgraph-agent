# -*- coding: utf-8 -*-
"""
IntentResult → 路由 + Action 决策（ind-11 Phase B）。

现网唯一应产出 route_intent / action 的模块（LangGraph planner 节点与 evaluate_intent 共用）。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from services.intent.models import IntentResult

ASK_USER = "ASK_USER"
CALL_TOOL = "CALL_TOOL"
MULTI = "MULTI"
SEARCH = "SEARCH"


def resolve_action_from_route(
    state: Dict[str, Any],
    *,
    slot_fill_applied: bool = False,
) -> Dict[str, Any]:
    """
    将已路由的 intent/params 映射为 action（原 planner_node 核心逻辑）。

    【Handler 模式】
    - 优先使用 Handler 注册器获取追问话术
    - 如果没有注册 Handler，回退到 write_action_flow

    ``slot_fill_applied=True`` 时跳过 try_fill_missing（已由 ``apply_slot_filling_to_route`` 完成）。
    """
    import logging
    _logger = logging.getLogger(__name__)
    _logger.info(
        "[resolve_action_from_route] IN | intent=%r | slots=%r | missing=%r | pending_intent=%r | slot_fill_applied=%r",
        state.get("intent"), state.get("slots"), state.get("missing"),
        state.get("pending_intent"), slot_fill_applied,
    )

    from tools.tool_schema import TOOL_SCHEMAS
    from services.intent.handlers import enter_slot_collection
    from services.langgraph_agent.nodes._helpers import try_fill_missing
    from services.intent.handlers import get_handler, is_write_tool

    if state.get("action") == ASK_USER:
        _logger.info("[resolve_action_from_route] PASS: already ASK_USER action")
        result = {
            "action": ASK_USER,
            "thought": state.get(
                "thought",
                "请补充更多信息，方便我准确帮您处理。",
            ),
        }
        # 【关键】如果 state 中有 pending_intent，也要传递下去
        if state.get("pending_intent"):
            result["pending_intent"] = state["pending_intent"]
            result["pending_params"] = state.get("pending_params") or state.get("slots") or {}
            result["pending_missing"] = state.get("pending_missing") or state.get("missing") or []
        return result

    intent = state.get("intent", "SEARCH")
    params = dict(state.get("slots") or {})
    missing = list(state.get("missing") or [])
    session_id = state.get("session_id") or ""

    _logger.info(
        "[resolve_action_from_route] after extract | intent=%r | params=%r | missing=%r",
        intent, params, missing,
    )

    # 【关键修复】intent 为 None 或 LOW_CONFIDENCE 时 → ASK_USER（不能 FALLBACK 到 SEARCH！）
    if intent is None or intent == "LOW_CONFIDENCE":
        _logger.info("[resolve_action_from_route] BRANCH: LOW_CONFIDENCE -> ASK_USER")
        return {
            "action": ASK_USER,
            "thought": state.get(
                "thought",
                "请补充更多信息，方便我准确帮您处理。",
            ),
            "pending_intent": None,
            "pending_params": params,
            "pending_missing": missing,
        }

    if intent == "SEARCH":
        _logger.info("[resolve_action_from_route] BRANCH: SEARCH")
        return {
            "action": SEARCH,
            "thought": "正在检索知识库...",
        }

    if intent == "HYBRID":
        _logger.info("[resolve_action_from_route] BRANCH: HYBRID")
        tool_names = [
            t.get("tool_name")
            for t in state.get("sub_tasks", [])
            if t.get("route") == "tool" and t.get("tool_name")
        ]
        label = "、".join(tool_names) if tool_names else "业务数据"
        patch = {
            "action": CALL_TOOL,
            "thought": f"正在查询业务数据并检索制度说明：{label}...",
            "slots": params,
            "sub_tasks": state.get("sub_tasks", []),
            "rag_tasks": state.get("rag_tasks", []),
            "execution_mode": "hybrid",
        }
        return patch

    if intent == "MULTI_TOOL":
        _logger.info("[resolve_action_from_route] BRANCH: MULTI_TOOL | missing=%r", missing)
        if missing:
            intent_for_ask = "query_employee_info"
            if slot_fill_applied:
                corrected, still_missing = params, list(missing)
            else:
                corrected, still_missing = try_fill_missing(
                    intent_for_ask, params, missing
                )
            if still_missing:
                question = enter_slot_collection(
                    session_id,
                    intent_for_ask,
                    corrected,
                    still_missing,
                    anchor_fallback=state.get("query", ""),
                    reason="multi_tool_collect",
                )
                return {
                    "action": ASK_USER,
                    "thought": question,
                    "pending_intent": intent_for_ask,
                    "pending_params": corrected,
                    "pending_missing": still_missing,
                }
            params = corrected
        tool_names = [
            t.get("tool_name")
            for t in state.get("sub_tasks", [])
            if t.get("tool_name")
        ]
        label = "、".join(tool_names) if tool_names else "业务数据"
        patch = {
            "action": MULTI,
            "thought": f"正在并行查询：{label}...",
            "slots": params,
            "sub_tasks": state.get("sub_tasks", []),
            "execution_mode": "parallel",
        }
        assert patch["action"] == MULTI and patch["execution_mode"] == "parallel", \
            f"MULTI_TOOL → action=MULTI/execution_mode=parallel，实际: {patch['action']}/{patch['execution_mode']}"
        return patch

    if intent == "DEPENDENT_TASKS":
        _logger.info("[resolve_action_from_route] BRANCH: DEPENDENT_TASKS")
        sub_tasks = state.get("sub_tasks", [])
        _logger.info("[resolve_action_from_route] DEPENDENT | params=%r missing=%r sub_tasks=%d", params, missing, len(sub_tasks))
        if sub_tasks:
            first = sub_tasks[0]
            merged_params = dict(params)
            if first.get("route") == "rag":
                rag_tasks = [
                    {"task_id": t.get("task_id"), "query": t.get("query")}
                    for t in sub_tasks
                    if t.get("route") == "rag"
                ]
                patch = {
                    "action": SEARCH,
                    "thought": "正在检索报销制度与流程...",
                    "sub_tasks": sub_tasks,
                    "rag_tasks": rag_tasks,
                    "current_task_id": first.get("task_id"),
                    "execution_mode": "dependent",
                    "completed_tasks": [],
                    "execution_variables": {},
                    "dag_tool_pairs": [],
                    "slots": merged_params,
                }
                assert patch["action"] == SEARCH and patch["execution_mode"] == "dependent", \
                    f"DEPENDENT_TASKS[rag] → action=SEARCH/execution_mode=dependent，实际: {patch['action']}/{patch['execution_mode']}"
                return patch
            merged_params.update(first.get("params") or {})
            patch = {
                "action": CALL_TOOL,
                "intent": intent,
                "slots": merged_params,
                "sub_tasks": sub_tasks,
                "current_task_id": first.get("task_id"),
                "execution_mode": "dependent",
                "completed_tasks": [],
                "execution_variables": {},
                "dag_tool_pairs": [],
            }
            assert patch["action"] == CALL_TOOL and patch["execution_mode"] == "dependent", \
                f"DEPENDENT_TASKS[tool] → action=CALL_TOOL/execution_mode=dependent，实际: {patch['action']}/{patch['execution_mode']}"
            return patch
        return {
            "action": SEARCH,
            "thought": "正在检索知识库...",
        }

    if intent in TOOL_SCHEMAS:
        _logger.info(
            "[resolve_action_from_route] BRANCH: TOOL_SCHEMA=%r | missing=%r | slot_fill_applied=%r",
            intent, missing, slot_fill_applied,
        )
        if missing:
            if slot_fill_applied:
                corrected, still_missing = params, list(missing)
                _logger.info(
                    "[resolve_action_from_route] slot_fill_applied=True, skip try_fill_missing | corrected=%r still_missing=%r",
                    corrected, still_missing,
                )
            else:
                corrected, still_missing = try_fill_missing(
                    intent, params, missing
                )
                _logger.info(
                    "[resolve_action_from_route] try_fill_missing | corrected=%r still_missing=%r",
                    corrected, still_missing,
                )
            if still_missing:
                # 降级场景：用 pending intent 的 handler 生成追问话术
                clarification_intent = intent
                route_transition = state.get("route_transition", "") or ""
                if route_transition.startswith("pending_leave:"):
                    clarification_intent = route_transition.split(":", 1)[1]
                elif route_transition.startswith("leave_"):
                    # 申请类型回复场景：route_transition="leave_slots"
                    clarification_intent = "submit_leave_approval"
                question, merged_params = _get_clarification_from_handler(
                    clarification_intent, corrected, still_missing, session_id,
                    anchor_fallback=state.get("query", ""),
                    reason="planner_collect",
                )
                _logger.info(
                    "[resolve_action_from_route] STILL_MISSING -> ASK_USER | question=%r",
                    question[:80],
                )
                # 降级场景：pending_intent 设为 submit_leave_approval
                pending_intent = intent
                if route_transition.startswith("pending_leave:"):
                    pending_intent = route_transition.split(":", 1)[1]
                elif route_transition.startswith("leave_"):
                    # 申请类型回复场景：route_transition="leave_slots"
                    pending_intent = "submit_leave_approval"
                return {
                    "action": ASK_USER,
                    "thought": question,
                    "pending_intent": pending_intent,
                    "pending_params": merged_params,
                    "pending_missing": still_missing,
                }
            params = corrected

        patch = {
            "action": CALL_TOOL,
            "intent": intent,
            "thought": f"准备调用 {intent}...",
            "slots": params,
        }
        _logger.info("[resolve_action_from_route] -> CALL_TOOL | intent=%r slots=%r", intent, params)
        return patch

    _logger.info("[resolve_action_from_route] FALLBACK -> SEARCH")
    return {
        "action": SEARCH,
        "thought": "正在检索知识库...",
    }


def _get_clarification_from_handler(
    intent: str,
    params: Dict[str, Any],
    missing: List[str],
    session_id: str,
    *,
    anchor_fallback: str = "",
    reason: str = "handler_collect",
) -> Tuple[str, Dict[str, Any]]:
    """
    【Handler 模式】使用 Handler 注册器获取追问话术，并将当前轮回复中的
    槽位（如 days=2）解析合并进 params。

    Returns:
        Tuple[str, Dict[str, Any]]: (追问话术, 合并后的 params)
    """
    from services.intent.handlers import (
        get_handler,
        preserve_anchor,
        is_write_tool,
        clarification_question,
    )
    from services.dialogue_manager import dm_enter

    # 使用 intent 的 handler
    handler = get_handler(intent)
    if handler and hasattr(handler, "clarification_question"):
        question = handler.clarification_question(missing)
    else:
        # 使用 handlers 中的 clarification_question
        question = clarification_question(intent, missing)

    # 写入 pending 状态
    slot_params = dict(params)
    if is_write_tool(intent):
        slot_params = preserve_anchor(
            slot_params,
            session_id=session_id,
            fallback_query=anchor_fallback,
        )

    # 解析当前轮回复，提取槽位并合并（如 days=2）
    query_for_parse = anchor_fallback or ""
    if handler and hasattr(handler, "parse_params"):
        parsed = handler.parse_params(query_for_parse)
        if parsed:
            for k, v in parsed.items():
                if v is not None:
                    slot_params.setdefault(k, v)
    elif intent == "submit_leave_approval":
        from services.intent.handlers.leave_handler import parse_leave_params
        parsed = parse_leave_params(query_for_parse)
        for k, v in parsed.items():
            if v is not None:
                slot_params.setdefault(k, v)

    dm_enter(
        session_id,
        intent,
        slot_params,
        missing,
        reason=reason,
    )

    return question, slot_params


def route_from_intent(
    intent_result: IntentResult,
    conf_meta: Dict[str, Any],
    *,
    query: str,
    session_id: str = "",
    history: Optional[List[dict]] = None,
    pending: Optional[Dict[str, Any]] = None,
    record_trace: bool = True,
) -> Dict[str, Any]:
    """
    IntentResult → 路由字段（route_intent / params / missing / sub_tasks）。

    不含 action / 澄清副作用；由 plan_from_intent 产出 action。
    """
    import logging
    _logger = logging.getLogger(__name__)
    _logger.info(
        "[route_from_intent] IN | ir_primary_intent=%r | ir_slots=%r | ir_missing=%r",
        intent_result.primary_intent, intent_result.slots, list(intent_result.missing),
    )

    from services.guardrails.tool_guard import (
        block_route_to_clarify,
        check_tool_execution_allowed,
    )
    from services.intent.route_map import map_intent_to_route
    from services.intent.rules_config import get_clarification_message
    from services.langgraph_agent.nodes._routing import _confidence_state_fields
    from services.intent_trace import record_classifier_resolution

    route = map_intent_to_route(intent_result)
    _logger.info(
        "[route_from_intent] map_intent_to_route -> intent=%r slots=%r missing=%r",
        route.get("intent"), route.get("slots"), route.get("missing"),
    )

    ok, reject_reason, clarification = check_tool_execution_allowed(
        query, route, pending=pending, history=history
    )
    _logger.info(
        "[route_from_intent] check_tool_execution_allowed -> ok=%r reject_reason=%r clarification=%r",
        ok, reject_reason, clarification,
    )
    if not ok:
        route = block_route_to_clarify(route, query, reject_reason, clarification)
        conf_meta["clarify_thought"] = clarification or get_clarification_message(
            query, reject_reason
        )
        conf_meta["clarify_reason"] = reject_reason or "tool_guard"
        conf_meta["clarify_source"] = "rules:tool_guard"
        conf_meta["confidence_resolved_by"] = "rules:tool_guard"

    out = dict(route)
    out.update(_confidence_state_fields(intent_result, conf_meta))
    _logger.info(
        "[route_from_intent] OUT -> intent=%r slots=%r missing=%r",
        out.get("intent"), out.get("slots"), out.get("missing"),
    )
    if record_trace:
        record_classifier_resolution(intent_result, conf_meta, out)
    return out




def plan_route_and_action(
    intent_result: IntentResult,
    conf_meta: Dict[str, Any],
    *,
    query: str,
    session_id: str = "",
    history: Optional[List[dict]] = None,
    pending: Optional[Dict[str, Any]] = None,
    record_trace: bool = True,
) -> Dict[str, Any]:
    """
    Planner 主路径：route → clarify 决策 → 补槽 → action。

    只有 clarify 路径和正常路径两条分支，共享补槽和 action 解析逻辑。
    """
    import logging
    _logger = logging.getLogger(__name__)
    _logger.info(
        "[plan_route_and_action] IN | ir_primary_intent=%r | ir_slots=%r | ir_missing=%r | ir_query_type=%r",
        intent_result.primary_intent, intent_result.slots, list(intent_result.missing),
        intent_result.query_type.value,
    )
    _logger.info("[plan_route_and_action] pending=%r", pending)

    # 新意图 → 清除残留 pending（但写工具的 pending 要保留以便继续补槽）
    if pending:
        pending_intent = pending.get("intent")
        # 写工具的 pending：只有在真正完成或明确取消时才清除
        from services.intent.handlers import is_pending_write_tool
        is_write_pending = is_pending_write_tool(pending)
        is_new_intent = intent_result.primary_intent not in (pending_intent, "LOW_CONFIDENCE", None, "")
        is_rag_query = intent_result.query_type.value in ("rag_query", "chat") if intent_result.query_type else False
        if is_write_pending and is_rag_query:
            # 写工具 pending 期间，用户问 RAG 问题 → 保留 pending（临时查询，不打断流程）
            _logger.info(
                "[plan_route_and_action] keep write pending during RAG query: intent=%r pending=%r",
                pending_intent, list((pending.get("params") or {}).keys()),
            )
        elif is_new_intent and not is_write_pending:
            _logger.warning(
                "[plan_route_and_action] NEW intent=%r vs pending_intent=%r — CLEAR pending",
                intent_result.primary_intent, pending_intent,
            )
            from services.memory_service import clear_pending_intent
            clear_pending_intent(session_id or "")
            pending = None
        elif is_new_intent and is_write_pending:
            # 写工具 pending 期间，用户换了新意图 → 清除 pending
            _logger.warning(
                "[plan_route_and_action] NEW intent=%r vs pending_write=%r — CLEAR pending",
                intent_result.primary_intent, pending_intent,
            )
            from services.memory_service import clear_pending_intent
            clear_pending_intent(session_id or "")
            pending = None

    from services.planning.clarify_decision import resolve_clarify_decision
    from services.planning.slot_filling import (
        apply_slot_filling_to_route,
        merge_route_into_agent_patch,
    )
    from services.intent_trace import record_classifier_resolution

    meta = dict(conf_meta)
    routed = route_from_intent(
        intent_result, meta, query=query, session_id=session_id,
        history=history, pending=pending, record_trace=False,
    )
    _logger.info(
        "[plan_route_and_action] after route_from_intent: intent=%r slots=%r missing=%r",
        routed.get("intent"), routed.get("slots"), routed.get("missing"),
    )

    # ---- Clarify 路径：必须经过 pending FSM merge_slot_from_reply ----
    clarify = resolve_clarify_decision(intent_result, meta, query)
    if clarify:
        _logger.info(
            "[plan_route_and_action] CLARIFY | intent=%r missing=%r",
            routed.get("intent"), routed.get("missing"),
        )
        routed = apply_slot_filling_to_route(routed)
        post_fill_missing = routed.get("missing", [])

        # 【刚性原则：绝对不绕过 pending FSM 的 merge_slot_from_reply】
        # 从 pending 恢复历史参数 + 解析当前轮回复 → 生成合并后的 slots
        from services.intent.handlers import merge_slot_from_reply
        # pending 包含第一轮识别的意图和已有参数，以此为基准合并
        pending_params = {}
        if pending:
            pending_intent = pending.get("intent")
            if pending_intent:
                from services.intent.handlers import get_handler
                handler = get_handler(pending_intent)
                if handler:
                    pending_params = handler.merge_params(
                        handler.preserve_anchor(
                            pending.get("params") or {},
                            session_id=session_id,
                        ),
                        dict(routed.get("slots") or {}),
                    )
                else:
                    pending_params = dict(pending.get("params") or {})
            else:
                pending_params = dict(routed.get("slots") or {})
        else:
            pending_params = dict(routed.get("slots") or {})

        merged_slots = merge_slot_from_reply(
            intent_result.primary_intent,
            pending_params,
            query,
            history,
        )
        _logger.info(
            "[plan_route_and_action] CLARIFY merge: before=%r after=%r",
            routed.get("slots"), merged_slots,
        )

        # 合并后重新计算 missing（使用实际意图，而非 routed 降级意图）
        from services.intent.handlers import compute_missing_fields
        rechecked_missing = compute_missing_fields(
            intent_result.primary_intent, merged_slots,
        )
        _logger.info(
            "[plan_route_and_action] CLARIFY missing: before=%r after=%r",
            post_fill_missing, rechecked_missing,
        )

        route_state = merge_route_into_agent_patch(routed)
        route_state["query"] = query
        route_state["session_id"] = session_id
        route_state["intent"] = intent_result.primary_intent
        route_state["slots"] = merged_slots
        route_state["missing"] = list(rechecked_missing)
        # 【关键】传递 clarify 生成的追问话术
        route_state["thought"] = clarify.get("thought", "请补充更多信息")

        result = resolve_action_from_route(route_state, slot_fill_applied=True)
        result["pending_missing"] = list(rechecked_missing)
        result["pending_params"] = merged_slots
        result["missing"] = list(rechecked_missing)

        # 【关键】action=ASK_USER 时必须写入 pending 状态，供下一轮加载
        # pending_intent 可能是 None（无特定 handler），但仍需保存追问话术
        if result.get("action") == ASK_USER:
            from services.dialogue_manager import dm_enter
            # 追问意图设为 CLARIFY_GENERIC（通用追问状态）
            pending_intent = result.get("pending_intent") or "CLARIFY_GENERIC"
            dm_enter(
                session_id,
                pending_intent,
                result.get("pending_params") or {},
                result.get("pending_missing") or [],
                reason="clarify_ask_user",
            )
            _logger.info(
                "[plan_route_and_action] CLARIFY -> dm_enter pending_intent=%r",
                pending_intent,
            )

        _logger.info(
            "[plan_route_and_action] CLARIFY OUT | action=%r intent=%r missing=%r pending_missing=%r pending_params=%r",
            result.get("action"), result.get("intent"), result.get("missing"), result.get("pending_missing"), result.get("pending_params"),
        )
        if record_trace:
            record_classifier_resolution(intent_result, meta, result)
        return result

    # ---- 正常路径：补槽 → action ----
    _logger.info(
        "[plan_route_and_action] apply_slot_filling_to_route IN: slots=%r missing=%r",
        routed.get("slots"), routed.get("missing"),
    )
    routed = apply_slot_filling_to_route(routed)
    _logger.info(
        "[plan_route_and_action] apply_slot_filling_to_route OUT: slots=%r missing=%r",
        routed.get("slots"), routed.get("missing"),
    )

    route_state = merge_route_into_agent_patch(routed)
    route_state["query"] = query
    route_state["session_id"] = session_id

    result = plan_action_from_routed_state(
        route_state,
        intent_result,
        meta,
        query=query,
        session_id=session_id,
        record_trace=record_trace,
        clarify_resolved=True,
    )

    # 【关键】正常路径中 ASK_USER 也要保存 pending（供下一轮加载）
    if result.get("action") == ASK_USER and result.get("pending_intent"):
        from services.dialogue_manager import dm_enter
        dm_enter(
            session_id,
            result["pending_intent"],
            result.get("pending_params") or {},
            result.get("pending_missing") or [],
            reason="normal_ask_user",
        )

    _logger.info(
        "[plan_route_and_action] OUT | action=%r | intent=%r | slots=%r | missing=%r",
        result.get("action"), result.get("intent"), result.get("slots"),
        result.get("missing"),
    )
    return result


def plan_action_from_routed_state(
    state: Dict[str, Any],
    intent_result: IntentResult,
    conf_meta: Dict[str, Any],
    *,
    query: str = "",
    session_id: str = "",
    record_trace: bool = True,
    clarify_resolved: bool = False,
) -> Dict[str, Any]:
    """
    路由 state 已就绪后产出 action。

    Args:
        state: 路由 state（含 intent / slots / missing / sub_tasks 等）
        clarify_resolved: clarify 已在 plan_route_and_action 中处理，此处跳过

    唯一出口：``resolve_action_from_route`` → action。
    """
    import logging
    _logger = logging.getLogger(__name__)

    meta = dict(conf_meta)

    # clarify_resolved=False 时才需要处理（plan_route_and_action 总是 True）
    if not clarify_resolved:
        from services.planning.clarify_decision import resolve_clarify_decision
        clarify = resolve_clarify_decision(intent_result, meta, query)
        if clarify:
            from services.langgraph_agent.nodes._routing import _confidence_state_fields
            meta["confidence_resolved_by"] = meta.get("confidence_resolved_by") or clarify.get("source", "rules:clarify")
            out = {
                "intent": "LOW_CONFIDENCE",
                "missing": [],
                "action": ASK_USER,
                "thought": clarify["thought"],
                **_confidence_state_fields(intent_result, meta),
            }
            if record_trace:
                from services.intent_trace import record_classifier_resolution
                record_classifier_resolution(intent_result, meta, out)
            return out

    # 正常路径：resolve_action_from_route → action
    merged = dict(state)
    if query:
        merged["query"] = query
    if session_id:
        merged["session_id"] = session_id

    slot_applied = bool(state.get("slot_fill_applied"))
    _logger.info(
        "[plan_action_from_routed_state] intent=%r slots=%r missing=%r slot_fill_applied=%r",
        merged.get("intent"), merged.get("slots"), merged.get("missing"), slot_applied,
    )
    action_part = resolve_action_from_route(merged, slot_fill_applied=slot_applied)
    out = {**merged, **action_part}

    _logger.info(
        "[plan_action_from_routed_state] OUT | action=%r intent=%r",
        out.get("action"), out.get("intent"),
    )
    if record_trace:
        from services.intent_trace import record_classifier_resolution
        record_classifier_resolution(intent_result, meta, out)
    return out


def plan_from_intent(
    intent_result: IntentResult,
    conf_meta: Dict[str, Any],
    *,
    query: str,
    session_id: str = "",
    history: Optional[List[dict]] = None,
    pending: Optional[Dict[str, Any]] = None,
    record_trace: bool = True,
) -> Dict[str, Any]:
    """完整 Plan（evaluate_intent 与 ``planner_node`` 共用 ``plan_route_and_action``）。"""
    return plan_route_and_action(
        intent_result,
        conf_meta,
        query=query,
        session_id=session_id,
        history=history,
        pending=pending,
        record_trace=record_trace,
    )
