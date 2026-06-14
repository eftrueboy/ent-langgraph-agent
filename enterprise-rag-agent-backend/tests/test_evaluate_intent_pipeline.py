# -*- coding: utf-8 -*-
"""⑤ 评估与现网 Planner 单路径对齐。"""
import pytest
from unittest.mock import patch

import evaluate_intent as ev


@pytest.mark.gate
def test_run_pipeline_routes_once_via_plan_route_and_action():
    """run_pipeline 不再双轨 route；route_from_intent 仅在 plan_route_and_action 内调用一次。"""
    from services.planning import plan_route_and_action
    from services.planning.plan_from_intent import route_from_intent

    with patch(
        "services.planning.plan_from_intent.route_from_intent",
        wraps=route_from_intent,
    ) as route_fn:
        with patch(
            "services.planning.plan_route_and_action",
            wraps=plan_route_and_action,
        ) as plan_fn:
            ev.run_pipeline("我想请假，需要什么流程")
            assert plan_fn.call_count == 1
            assert route_fn.call_count == 1


@pytest.mark.gate
def test_run_pipeline_route_intent_from_plan():
    actual, _ = ev.run_pipeline("我想请假，需要什么流程")
    assert actual.get("route_intent") == "SEARCH"
    assert actual.get("action") == "SEARCH"
