# -*- coding: utf-8 -*-
"""P2：模糊句 → LOW 置信度 → ASK_USER（不默认 RAG）"""
import sys

sys.stdout.reconfigure(encoding="utf-8")

from services.intent import classify_intent, QueryType
from services.intent.confidence_routing import apply_confidence_routing
from services.planning import map_intent_to_route
from services.planning import plan_from_intent
from services.langgraph_agent.state import Action


def _resolve(query: str, history=None):
    r = classify_intent(query, history=history or [])
    r2, meta = apply_confidence_routing(r, query, history=history or [])
    route = map_intent_to_route(r2)
    plan = plan_from_intent(r2, meta, query=query, record_trace=False)
    return r2, meta, route, plan


print("=" * 70)
print("P2 模糊意图测试")
print("=" * 70)

cases = [
    ("我想请假", QueryType.LOW_CONFIDENCE, "rules:clarify", Action.ASK_USER.value),
    ("想请假", QueryType.LOW_CONFIDENCE, "rules:clarify", Action.ASK_USER.value),
    ("帮我查一下", QueryType.LOW_CONFIDENCE, "rules:clarify", Action.ASK_USER.value),
    ("我要请假", QueryType.TOOL_ACTION, "rules", None),
    ("我想请假，需要什么流程", QueryType.RAG_QUERY, "rules", None),
    ("帮我请假", QueryType.TOOL_ACTION, "rules", None),
]

all_ok = True
for query, exp_type, exp_resolved, exp_action in cases:
    r2, meta, route, plan = _resolve(query)
    type_ok = r2.query_type == exp_type
    resolved_ok = (
        exp_resolved in meta.get("confidence_resolved_by", "")
        if exp_resolved != "rules"
        else meta.get("confidence_resolved_by") == "rules"
    )
    action = plan.get("action")
    action_ok = (action == exp_action) if exp_action else action not in (Action.ASK_USER.value,)
    route_ok = route["intent"] != "SEARCH" if exp_type == QueryType.LOW_CONFIDENCE else True
    if exp_type == QueryType.TOOL_ACTION:
        route_ok = route.get("intent") == "submit_leave_approval"
    if exp_type == QueryType.RAG_QUERY:
        route_ok = route.get("intent") == "SEARCH"

    ok = type_ok and resolved_ok and action_ok and route_ok
    all_ok = all_ok and ok
    status = "OK" if ok else "FAIL"
    print(f"{status} | {query}")
    print(f"     type={r2.query_type.value} (期望 {exp_type.value})")
    print(f"     resolved={meta.get('confidence_resolved_by')}")
    print(f"     action={action} route={route.get('intent')}")
    if not ok:
        print(f"     thought={plan.get('thought', '')[:60]}...")
    print()

assert all_ok, "部分用例未通过"
print("P2 测试全部通过")
