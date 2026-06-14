# -*- coding: utf-8 -*-
from services.intent.llm_schema import validate_arbitration_payload


def test_valid_tool_route():
    ok, errs = validate_arbitration_payload({
        "route": "tool",
        "tool": "query_salary",
        "clarification": None,
        "reason": "查薪资",
    })
    assert ok and not errs


def test_invalid_route():
    ok, errs = validate_arbitration_payload({
        "route": "unknown",
        "tool": None,
        "clarification": None,
        "reason": "x",
    })
    assert not ok


def test_ask_user_requires_clarification():
    ok, errs = validate_arbitration_payload({
        "route": "ask_user",
        "tool": None,
        "clarification": "",
        "reason": "模糊",
    })
    assert not ok


def test_schema_invalid_tool():
    ok, errs = validate_arbitration_payload({
        "route": "tool",
        "tool": "not_a_tool",
        "clarification": None,
        "reason": "bad",
    })
    assert not ok
