# -*- coding: utf-8 -*-
"""Planner 决策层（ind-11 Phase B）。"""
from .intent_state import intent_result_to_understanding_state, understanding_to_intent_result
from .plan_from_intent import (
    plan_action_from_routed_state,
    plan_from_intent,
    plan_route_and_action,
    resolve_action_from_route,
    route_from_intent,
)
from services.intent.route_map import map_intent_to_route  # planner 内部，非 Intent 公共 API
from .slot_filling import (
    apply_slot_filling_to_route,
    merge_route_into_agent_patch,
    route_and_fill_slots,
)

_REPLAN_EXPORTS = frozenset({
    "find_next_dependent_tool",
    "replan_after_rag",
    "replan_after_tool",
    "replan_collect_slots",
    "replan_dependent_after_rag",
    "replan_dag_call_next",
    "replan_guard_ask_user",
    "replan_tool_missing_from_error",
})


def __getattr__(name: str):
    if name in _REPLAN_EXPORTS:
        from . import replan as _replan

        return getattr(_replan, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "intent_result_to_understanding_state",
    "understanding_to_intent_result",
    "route_from_intent",
    "map_intent_to_route",
    "plan_from_intent",
    "plan_route_and_action",
    "plan_action_from_routed_state",
    "resolve_action_from_route",
    "apply_slot_filling_to_route",
    "route_and_fill_slots",
    "merge_route_into_agent_patch",
    "find_next_dependent_tool",
    "replan_after_rag",
    "replan_after_tool",
    "replan_collect_slots",
    "replan_dependent_after_rag",
    "replan_dag_call_next",
    "replan_guard_ask_user",
    "replan_tool_missing_from_error",
]
