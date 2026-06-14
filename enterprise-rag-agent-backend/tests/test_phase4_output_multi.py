# -*- coding: utf-8 -*-
"""Phase 4：Output Guard 热路径 + MULTI action。"""
import pytest

from services.guardrails import (
    FALLBACK_OUTPUT_MESSAGE,
    finalize_output,
    guard_stream_delta,
    validate_output,
)
from services.intent import classify_intent, apply_confidence_routing
from services.planning import plan_from_intent, route_from_intent
from services.langgraph_agent.edges import route_after_planner
from services.langgraph_agent.state import Action


@pytest.mark.gate
def test_finalize_output_fallback_on_empty():
    text, ok, reason = finalize_output("   ")
    assert not ok
    assert reason == "empty_output"
    assert text == FALLBACK_OUTPUT_MESSAGE


@pytest.mark.gate
def test_guard_stream_delta_strips_control_chars():
    assert guard_stream_delta("a\x00b") == "ab"


@pytest.mark.gate
def test_executor_stream_yields_guarded_chunks():
    import asyncio
    from services.executor_service import stream_generate

    async def _run():
        ref = [""]
        chunks = []
        async for d in stream_generate(
            [{"role": "user", "content": "hi"}],
            ref,
        ):
            chunks.append(d)
        return chunks, ref[0]

    try:
        chunks, full = asyncio.run(_run())
    except Exception:
        pytest.skip("Executor 服务不可用")
    for c in chunks:
        assert "\x00" not in c
    if full:
        assert "\x00" not in full


@pytest.mark.gate
def test_multi_tool_planner_action_multi():
    q = "李四在哪个部门？考勤怎么样"
    r = classify_intent(q)
    r2, meta = apply_confidence_routing(r, q)
    route = route_from_intent(r2, meta, query=q, record_trace=False)
    assert route["intent"] == "MULTI_TOOL"
    plan = plan_from_intent(r2, meta, query=q, record_trace=False)
    assert plan["action"] == "MULTI"
    assert plan.get("execution_mode") == "parallel"
    assert route_after_planner({"action": Action.MULTI.value}) == "call_tool"


@pytest.mark.gate
def test_validate_output_ok():
    ok, reason = validate_output("正常回答")
    assert ok and reason == "ok"
