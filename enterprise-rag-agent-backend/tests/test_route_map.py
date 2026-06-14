# -*- coding: utf-8 -*-
"""route_map / map_intent_to_route 冒烟。"""
import pytest

from services.intent import classify_intent
from services.planning import map_intent_to_route


@pytest.mark.gate
@pytest.mark.parametrize(
    "query",
    [
        "张三的工资是多少",
        "李四在哪个部门？考勤怎么样",
        "报销流程是什么",
    ],
)
def test_map_intent_to_route_smoke(query):
    r = classify_intent(query)
    route = map_intent_to_route(r)
    assert route.get("intent")
